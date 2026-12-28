/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#include "TritonToGraph/Z3SemanticSolver.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"
#include "triton/Dialect/Triton/IR/Types.h"

#include <z3++.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace mlir::triton::cfg {
namespace {

constexpr llvm::StringLiteral kProofBackendName = "z3-bv-v1";

static std::optional<unsigned> getBitWidth(Type type) {
  if (auto integer = dyn_cast<IntegerType>(type))
    return integer.getWidth();
  if (auto floating = dyn_cast<FloatType>(type))
    return floating.getWidth();
  if (isa<IndexType>(type))
    return 64;
  // TensorIndexSemantics models a pointer as its fixed-width address value.
  // Keep this identical to the concrete fingerprint evaluator: pointer
  // values are 64-bit bit-vectors and pointer arithmetic wraps modulo 2^64.
  if (isa<triton::PointerType>(type))
    return 64;
  return std::nullopt;
}

namespace {
// Polynomial normal form over the ring Z/2^W decides pure +/-/* bit-vector
// identities exactly.  Bit-vector SAT engines routinely fail to prove
// equivalences of two different multiplication trees (resolution requires
// exponentially many steps), while expansion into monomials is a complete
// decision procedure for the add/mul/sub fragment.  A pair whose value
// difference normalizes to the zero polynomial is proven equivalent.
struct PolyMonomialLess {
  bool operator()(const std::vector<std::pair<uint64_t, uint64_t>> &lhs,
                  const std::vector<std::pair<uint64_t, uint64_t>> &rhs) const {
    return lhs < rhs;
  }
};
using PolyMonomial = std::vector<std::pair<uint64_t, uint64_t>>;
using PolyNormalForm = std::map<PolyMonomial, uint64_t, PolyMonomialLess>;

struct PolynomialBuilder {
  z3::context &context;
  unsigned width;
  uint64_t mask;
  static constexpr size_t kMaximumMonomials = 4096;
  static constexpr uint64_t kMaximumExponent = 1u << 16;

  bool prune(PolyNormalForm &poly) const {
    for (auto it = poly.begin(); it != poly.end();) {
      if (it->second == 0)
        it = poly.erase(it);
      else
        ++it;
    }
    return poly.size() <= kMaximumMonomials;
  }

  static PolyMonomial multiplyMonomials(const PolyMonomial &lhs,
                                        const PolyMonomial &rhs) {
    PolyMonomial merged;
    merged.reserve(lhs.size() + rhs.size());
    size_t i = 0;
    size_t j = 0;
    while (i < lhs.size() && j < rhs.size()) {
      if (lhs[i].first < rhs[j].first) {
        merged.push_back(lhs[i]);
        ++i;
      } else if (rhs[j].first < lhs[i].first) {
        merged.push_back(rhs[j]);
        ++j;
      } else {
        uint64_t exponent = lhs[i].second + rhs[j].second;
        if (exponent > kMaximumExponent)
          exponent = kMaximumExponent + 1;
        merged.emplace_back(lhs[i].first, exponent);
        ++i;
        ++j;
      }
    }
    merged.insert(merged.end(), lhs.begin() + i, lhs.end());
    merged.insert(merged.end(), rhs.begin() + j, rhs.end());
    return merged;
  }

  uint64_t multiplyCoefficients(uint64_t lhs, uint64_t rhs) const {
    if (width <= 32)
      return (lhs * rhs) & mask;
    __uint128_t product = (__uint128_t)lhs * (__uint128_t)rhs;
    return (uint64_t)(product & (__uint128_t)mask);
  }

  bool addInto(PolyNormalForm &dst, const PolyNormalForm &src,
               bool negate) const {
    for (const auto &entry : src) {
      uint64_t coefficient = entry.second;
      if (negate)
        coefficient = (mask + 1 - coefficient) & mask;
      uint64_t &slot = dst[entry.first];
      slot = (slot + coefficient) & mask;
    }
    return prune(dst);
  }

  bool multiplyInto(PolyNormalForm &dst, const PolyNormalForm &src) const {
    PolyNormalForm product;
    for (const auto &lhs : dst) {
      for (const auto &rhs : src) {
        uint64_t coefficient = multiplyCoefficients(lhs.second, rhs.second);
        if (coefficient == 0)
          continue;
        PolyMonomial monomial = multiplyMonomials(lhs.first, rhs.first);
        uint64_t &slot = product[monomial];
        slot = (slot + coefficient) & mask;
        if (product.size() > kMaximumMonomials)
          return false;
      }
    }
    if (!prune(product))
      return false;
    dst = std::move(product);
    return true;
  }

  bool build(const z3::expr &expression, PolyNormalForm &out) const {
    z3::func_decl declaration = expression.decl();
    unsigned kind = declaration.decl_kind();
    if (kind == Z3_OP_BNUM) {
      uint64_t value = 0;
      if (!Z3_get_numeral_uint64(context, expression, &value))
        return false;
      out.emplace(PolyMonomial{}, value & mask);
      return true;
    }
    if (kind == Z3_OP_BADD || kind == Z3_OP_BSUB) {
      out.clear();
      for (unsigned index = 0; index < expression.num_args(); ++index) {
        PolyNormalForm term;
        if (!build(expression.arg(index), term))
          return false;
        bool negate = (kind == Z3_OP_BSUB && index > 0);
        if (!addInto(out, term, negate))
          return false;
      }
      return true;
    }
    if (kind == Z3_OP_BNEG) {
      PolyNormalForm term;
      if (!build(expression.arg(0), term))
        return false;
      out.clear();
      return addInto(out, term, /*negate=*/true);
    }
    if (kind == Z3_OP_BMUL) {
      out.clear();
      out.emplace(PolyMonomial{}, 1);
      for (unsigned index = 0; index < expression.num_args(); ++index) {
        PolyNormalForm factor;
        if (!build(expression.arg(index), factor))
          return false;
        if (!multiplyInto(out, factor))
          return false;
      }
      return true;
    }
    if (expression.num_args() == 0) {
      // Uninterpreted atoms are shared across both sides through the worker
      // atom cache, so the AST identity is a sound variable key here.
      // Boolean atoms have no polynomial semantics and stay unsupported.
      if (expression.get_sort().is_bool())
        return false;
      out.clear();
      out.emplace(PolyMonomial{{Z3_get_ast_id(context, expression), 1}}, 1);
      return true;
    }
    return false;
  }

  // Decides the truth value of a boolean condition built from +/-/*
  // arithmetic equalities.  Returns nullopt when the fragment cannot decide
  // it.  Only a "false" result is used by callers: a non-zero normal form
  // difference does not imply functional difference modulo a composite
  // modulus, so undecided cases never claim a proof.
  std::optional<bool> evaluateTruth(const z3::expr &expression) const {
    z3::func_decl declaration = expression.decl();
    unsigned kind = declaration.decl_kind();
    if (kind == Z3_OP_TRUE)
      return true;
    if (kind == Z3_OP_FALSE)
      return false;
    if (kind == Z3_OP_NOT) {
      std::optional<bool> inner = evaluateTruth(expression.arg(0));
      if (!inner)
        return std::nullopt;
      return !*inner;
    }
    if (kind == Z3_OP_AND || kind == Z3_OP_OR) {
      bool sawUndecided = false;
      bool accumulator = (kind == Z3_OP_AND);
      for (unsigned index = 0; index < expression.num_args(); ++index) {
        std::optional<bool> term = evaluateTruth(expression.arg(index));
        if (!term) {
          sawUndecided = true;
          continue;
        }
        accumulator =
            (kind == Z3_OP_AND) ? (accumulator && *term) : (accumulator || *term);
        if (kind == Z3_OP_AND && !accumulator)
          return false;
        if (kind == Z3_OP_OR && accumulator)
          return true;
      }
      if (sawUndecided)
        return std::nullopt;
      return accumulator;
    }
    if (kind == Z3_OP_EQ && expression.num_args() == 2) {
      PolyNormalForm lhs;
      PolyNormalForm rhs;
      if (!build(expression.arg(0), lhs) || !build(expression.arg(1), rhs))
        return std::nullopt;
      // Identical normal forms make the equality a genuine algebraic
      // identity; different normal forms prove nothing modulo 2^W.
      if (lhs == rhs)
        return true;
      return std::nullopt;
    }
    return std::nullopt;
  }
};
} // namespace

static std::optional<bool>
getBooleanLiteral(const TensorSemanticExpr &expression) {
  if (!expression || expression.getKind() != TensorSemanticKind::Boolean)
    return std::nullopt;
  auto attribute = dyn_cast_or_null<BoolAttr>(expression.getPayload());
  if (!attribute)
    return std::nullopt;
  return attribute.getValue();
}

static bool sameExpression(const TensorSemanticExpr &lhs,
                           const TensorSemanticExpr &rhs) {
  if (static_cast<bool>(lhs) != static_cast<bool>(rhs))
    return false;
  return !lhs || lhs.structurallyEquals(rhs);
}

static bool sameNonValueDomains(const TensorDenotation &lhs,
                                const TensorDenotation &rhs) {
  if (lhs.shape != rhs.shape || lhs.layoutIdentity != rhs.layoutIdentity ||
      lhs.resultIndices.size() != rhs.resultIndices.size() ||
      lhs.isMemoryStateToken != rhs.isMemoryStateToken ||
      lhs.isLaunchStateToken != rhs.isLaunchStateToken ||
      lhs.isBufferStateToken != rhs.isBufferStateToken)
    return false;
  // Keep this gate identical to SemanticEquivalenceOracle::compareImpl.
  // Static dimensions do not observe shape-symbol spellings. Dynamic
  // dimensions do, and the primary oracle has already rejected an absent,
  // unknown, conflicting, or unequal symbol before invoking this fallback.
  for (auto [dimension, extent] : llvm::enumerate(lhs.shape)) {
    if (!ShapedType::isDynamic(extent))
      continue;
    if (lhs.shapeSymbols.size() != lhs.shape.size() ||
        rhs.shapeSymbols.size() != rhs.shape.size() ||
        lhs.shapeSymbols[dimension] != rhs.shapeSymbols[dimension])
      return false;
  }
  for (auto [lhsIndex, rhsIndex] :
       llvm::zip_equal(lhs.resultIndices, rhs.resultIndices))
    if (!lhsIndex.structurallyEquals(rhsIndex))
      return false;
  if (!sameExpression(lhs.effect, rhs.effect) ||
      !sameExpression(lhs.memory, rhs.memory) ||
      !sameExpression(lhs.memoryDefined, rhs.memoryDefined) ||
      !sameExpression(lhs.launch, rhs.launch) ||
      !sameExpression(lhs.launchDefined, rhs.launchDefined))
    return false;
  // Buffer is observable only for buffer-state tokens. Ordinary value
  // denotations may retain bookkeeping expressions that are intentionally
  // ignored by the primary oracle.
  return !lhs.isBufferStateToken ||
         (sameExpression(lhs.buffer, rhs.buffer) &&
          sameExpression(lhs.bufferDefined, rhs.bufferDefined));
}

static bool isShiftAmountValidity(
    const TensorSemanticExpr &expression,
    TensorSemanticExpr &amount) {
  if (expression.getKind() != TensorSemanticKind::ApplyUnary ||
      expression.getOperands().size() != 1)
    return false;
  auto payload = dyn_cast_or_null<DictionaryAttr>(expression.getPayload());
  auto role = payload ? dyn_cast_or_null<StringAttr>(
                            payload.get("semantic_role"))
                      : StringAttr{};
  if (!role || role.getValue() != "shift_amount_valid")
    return false;
  amount = expression.getOperands().front();
  return true;
}

static void collectConjunctiveShiftAmounts(
    const TensorSemanticExpr &condition,
    SmallVectorImpl<TensorSemanticExpr> &amounts) {
  if (condition.getKind() == TensorSemanticKind::And) {
    for (const TensorSemanticExpr &operand : condition.getOperands())
      collectConjunctiveShiftAmounts(operand, amounts);
    return;
  }
  TensorSemanticExpr amount;
  if (!isShiftAmountValidity(condition, amount))
    return;
  if (!llvm::any_of(amounts, [&](const TensorSemanticExpr &existing) {
        return existing.structurallyEquals(amount);
      }))
    amounts.push_back(std::move(amount));
}

static SmallVector<GraphSemanticDomain, 10>
getVerifiedDomains(const TensorDenotation &denotation) {
  SmallVector<GraphSemanticDomain, 10> domains = {
      GraphSemanticDomain::Shape, GraphSemanticDomain::Index,
      GraphSemanticDomain::Layout, GraphSemanticDomain::Value,
      GraphSemanticDomain::Definedness};
  if (denotation.effect)
    domains.push_back(GraphSemanticDomain::Effect);
  if (denotation.memory)
    domains.push_back(GraphSemanticDomain::Memory);
  if (denotation.launch)
    domains.push_back(GraphSemanticDomain::Launch);
  if (denotation.isBufferStateToken && denotation.buffer)
    domains.push_back(GraphSemanticDomain::Buffer);
  return domains;
}

struct CachedTranslation {
  TensorSemanticExpr source;
  z3::expr translated;
};

using TranslationCache = std::unordered_map<const void *, CachedTranslation>;
using AtomCache = std::map<std::string, z3::expr>;
using UninterpretedFunctionCache = std::map<std::string, z3::func_decl>;

class ExpressionTranslator {
public:
  ExpressionTranslator(z3::context &context, TranslationCache &translated,
                       AtomCache &atoms,
                       UninterpretedFunctionCache &uninterpretedFunctions)
      : context(context), translated(translated), atoms(atoms),
        uninterpretedFunctions(uninterpretedFunctions) {}

  std::optional<z3::expr> translate(const TensorSemanticExpr &expression) {
    if (!expression) {
      error = "missing semantic expression";
      return std::nullopt;
    }
    auto cached = translated.find(expression.getAsOpaquePointer());
    if (cached != translated.end() &&
        cached->second.source.structurallyEquals(expression))
      return cached->second.translated;

    std::optional<z3::expr> result = translateImpl(expression);
    if (result)
      translated.insert_or_assign(expression.getAsOpaquePointer(),
                                  CachedTranslation{expression, *result});
    return result;
  }

  StringRef getError() const { return error; }

private:
  std::optional<z3::expr> fail(const TensorSemanticExpr &expression,
                               StringRef reason) {
    std::string rendered;
    llvm::raw_string_ostream stream(rendered);
    expression.print(stream);
    stream.flush();
    error = (llvm::Twine(reason) + ": " + rendered).str();
    return std::nullopt;
  }

  std::optional<z3::expr> atom(const TensorSemanticExpr &expression,
                               bool booleanSort) {
    std::string key;
    llvm::raw_string_ostream stream(key);
    stream << (booleanSort ? "bool:" : "bv:");
    expression.print(stream);
    stream.flush();
    auto found = atoms.find(key);
    if (found != atoms.end())
      return found->second;

    std::optional<unsigned> width = getBitWidth(expression.getType());
    if (!booleanSort && (!width || *width == 0))
      return fail(expression, "Z3 backend does not support this atom type");
    z3::expr variable = booleanSort ? context.bool_const(key.c_str())
                                    : context.bv_const(key.c_str(), *width);
    atoms.emplace(key, variable);
    return variable;
  }

  std::optional<z3::expr> operand(const TensorSemanticExpr &expression,
                                  unsigned index) {
    if (index >= expression.getOperands().size())
      return fail(expression, "semantic node has too few operands");
    return translate(expression.getOperands()[index]);
  }

  std::optional<z3::expr> requireBool(const TensorSemanticExpr &expression,
                                      unsigned index) {
    std::optional<z3::expr> value = operand(expression, index);
    if (!value || !value->is_bool()) {
      if (value)
        fail(expression, "expected a Boolean operand");
      return std::nullopt;
    }
    return value;
  }

  std::optional<z3::expr> requireBitVector(const TensorSemanticExpr &expression,
                                           unsigned index) {
    std::optional<z3::expr> value = operand(expression, index);
    if (!value)
      return std::nullopt;
    // TensorIndexSemantics uses MLIR i1 both as a predicate and as a one-bit
    // integer.  Keep predicates as native Z3 Bool values, but convert them to
    // BV1 exactly when an integer operation consumes the value.
    if (value->is_bool())
      return z3::ite(*value, context.bv_val(1, 1), context.bv_val(0, 1));
    if (!value->is_bv())
      return fail(expression, "expected a bit-vector operand");
    return value;
  }

  std::optional<z3::expr>
  requireUnsignedBitVector(const TensorSemanticExpr &expression,
                           unsigned index, unsigned width) {
    std::optional<z3::expr> value = requireBitVector(expression, index);
    if (!value || width == 0)
      return std::nullopt;
    unsigned inputWidth = value->get_sort().bv_size();
    if (inputWidth == width)
      return value;
    if (inputWidth < width)
      return z3::zext(*value, width - inputWidth);
    return value->extract(width - 1, 0);
  }

  // Memory contents and address validity are arbitrary functions of the
  // incoming MemoryState and the byte address.  Encoding them as shared
  // uninterpreted functions gives Z3 exactly the congruence property required
  // by masked-address proofs: equal states and equal addresses imply equal
  // reads/validity, while no value relationship is invented for distinct
  // addresses.  A per-expression atom would lose that implication and leave
  // otherwise elementary load/store equivalences Unknown.
  std::optional<z3::expr>
  uninterpretedApplication(const TensorSemanticExpr &expression,
                           bool booleanResult) {
    const ArrayRef<TensorSemanticExpr> operands = expression.getOperands();
    if (operands.empty())
      return fail(expression,
                  "uninterpreted semantic primitive has no operands");

    std::vector<z3::expr> arguments;
    std::vector<z3::sort> domain;
    arguments.reserve(operands.size());
    domain.reserve(operands.size());
    for (const TensorSemanticExpr &operandExpression : operands) {
      std::optional<z3::expr> argument = translate(operandExpression);
      if (!argument)
        return std::nullopt;
      domain.push_back(argument->get_sort());
      arguments.push_back(*argument);
    }

    z3::sort range = context.bool_sort();
    if (!booleanResult) {
      std::optional<unsigned> width = getBitWidth(expression.getType());
      if (!width || *width == 0)
        return fail(expression,
                    "uninterpreted semantic result has no bit width");
      range = context.bv_sort(*width);
    }

    std::string key =
        (llvm::Twine(static_cast<unsigned>(expression.getKind())) + ":")
            .str();
    for (const z3::sort &sort : domain)
      key += sort.to_string() + ":";
    key += "->" + range.to_string();

    auto found = uninterpretedFunctions.find(key);
    if (found == uninterpretedFunctions.end()) {
      std::string name =
          (llvm::Twine("ags_uf_") +
           llvm::Twine(static_cast<unsigned>(expression.getKind())) + "_" +
           llvm::Twine(uninterpretedFunctions.size()))
              .str();
      z3::func_decl declaration = context.function(
          name.c_str(), domain.size(), domain.data(), range);
      found = uninterpretedFunctions.emplace(key, declaration).first;
    }
    return found->second(arguments.size(), arguments.data());
  }

  std::optional<z3::expr> translateImpl(const TensorSemanticExpr &expression) {
    const TensorSemanticKind kind = expression.getKind();
    const ArrayRef<TensorSemanticExpr> operands = expression.getOperands();
    switch (kind) {
    case TensorSemanticKind::Symbol:
    case TensorSemanticKind::Element:
    case TensorSemanticKind::BoundIndex:
      return atom(expression, getBitWidth(expression.getType()) == 1);
    case TensorSemanticKind::Defined:
    case TensorSemanticKind::BufferValid:
      // Definedness is an independent predicate unless its construction was
      // reduced by the semantic normalizer.  Modeling it as a shared Boolean
      // atom is conservative: it may miss a proof but cannot invent one.
      return atom(expression, true);
    case TensorSemanticKind::MemoryValid:
      return uninterpretedApplication(expression, /*booleanResult=*/true);
    case TensorSemanticKind::MemoryRead:
      return uninterpretedApplication(expression, /*booleanResult=*/false);
    case TensorSemanticKind::Integer: {
      auto attribute = dyn_cast_or_null<IntegerAttr>(expression.getPayload());
      std::optional<unsigned> width = getBitWidth(expression.getType());
      if (!attribute || !width || *width == 0 || *width > 64)
        return fail(expression, "unsupported integer literal");
      if (*width == 1)
        return context.bool_val(attribute.getValue().isOne());
      return context.bv_val(attribute.getValue().getZExtValue(), *width);
    }
    case TensorSemanticKind::Boolean: {
      auto attribute = dyn_cast_or_null<BoolAttr>(expression.getPayload());
      if (!attribute)
        return fail(expression, "Boolean literal has no BoolAttr payload");
      return context.bool_val(attribute.getValue());
    }
    case TensorSemanticKind::Unobserved: {
      // TensorDenotation is a partial function. The final inequivalence query
      // compares Value only under lhsValid && rhsValid, so a bottom value in
      // an inactive lazy-select arm may be totalized to one canonical zero.
      // This matches concrete fingerprint evaluation and does not assign an
      // observable value outside the denotation's Defined domain.
      std::optional<unsigned> width = getBitWidth(expression.getType());
      if (!width || *width == 0)
        return fail(expression, "unobserved value has no integer bit width");
      if (*width == 1)
        return context.bool_val(false);
      return context.bv_val(0, *width);
    }
    case TensorSemanticKind::Not: {
      std::optional<z3::expr> value = operand(expression, 0);
      if (!value)
        return std::nullopt;
      if (value->is_bool())
        return !*value;
      if (value->is_bv())
        return ~*value;
      return fail(expression, "not expects Boolean or bit-vector input");
    }
    case TensorSemanticKind::And:
    case TensorSemanticKind::Or:
    case TensorSemanticKind::Xor: {
      if (operands.empty())
        return fail(expression, "Boolean connective has no operands");
      std::optional<z3::expr> result = requireBool(expression, 0);
      if (!result)
        return std::nullopt;
      for (unsigned index = 1; index < operands.size(); ++index) {
        std::optional<z3::expr> rhs = requireBool(expression, index);
        if (!rhs)
          return std::nullopt;
        if (kind == TensorSemanticKind::And)
          result = *result && *rhs;
        else if (kind == TensorSemanticKind::Or)
          result = *result || *rhs;
        else
          result = *result != *rhs;
      }
      return result;
    }
    case TensorSemanticKind::BitwiseAnd:
    case TensorSemanticKind::BitwiseOr:
    case TensorSemanticKind::BitwiseXor:
    case TensorSemanticKind::Add:
    case TensorSemanticKind::Subtract:
    case TensorSemanticKind::Multiply:
    case TensorSemanticKind::IntegerDivide:
    case TensorSemanticKind::SignedRemainder:
    case TensorSemanticKind::ShiftLeft:
    case TensorSemanticKind::ShiftRightLogical:
    case TensorSemanticKind::ShiftRightArithmetic: {
      std::optional<z3::expr> lhs = requireBitVector(expression, 0);
      std::optional<z3::expr> rhs = requireBitVector(expression, 1);
      if (!lhs || !rhs)
        return std::nullopt;
      if ((kind == TensorSemanticKind::ShiftLeft ||
           kind == TensorSemanticKind::ShiftRightLogical ||
           kind == TensorSemanticKind::ShiftRightArithmetic) &&
          lhs->get_sort().bv_size() != rhs->get_sort().bv_size()) {
        unsigned lhsWidth = lhs->get_sort().bv_size();
        unsigned rhsWidth = rhs->get_sort().bv_size();
        if (rhsWidth < lhsWidth)
          rhs = z3::zext(*rhs, lhsWidth - rhsWidth);
        else
          rhs = rhs->extract(lhsWidth - 1, 0);
      }
      if (lhs->get_sort().bv_size() != rhs->get_sort().bv_size())
        return fail(expression, "bit-vector widths differ");
      std::optional<z3::expr> computed;
      switch (kind) {
      case TensorSemanticKind::BitwiseAnd:
        computed = *lhs & *rhs;
        break;
      case TensorSemanticKind::BitwiseOr:
        computed = *lhs | *rhs;
        break;
      case TensorSemanticKind::BitwiseXor:
        computed = *lhs ^ *rhs;
        break;
      case TensorSemanticKind::Add:
        computed = *lhs + *rhs;
        break;
      case TensorSemanticKind::Subtract:
        computed = *lhs - *rhs;
        break;
      case TensorSemanticKind::Multiply:
        computed = *lhs * *rhs;
        break;
      case TensorSemanticKind::IntegerDivide:
        computed = z3::udiv(*lhs, *rhs);
        break;
      case TensorSemanticKind::SignedRemainder:
        computed = z3::srem(*lhs, *rhs);
        break;
      case TensorSemanticKind::ShiftLeft:
        computed = z3::shl(*lhs, *rhs);
        break;
      case TensorSemanticKind::ShiftRightLogical:
        computed = z3::lshr(*lhs, *rhs);
        break;
      case TensorSemanticKind::ShiftRightArithmetic:
        computed = z3::ashr(*lhs, *rhs);
        break;
      default:
        llvm_unreachable("handled bit-vector operation");
      }
      if (getBitWidth(expression.getType()) == 1)
        return *computed == context.bv_val(1, 1);
      return computed;
    }
    case TensorSemanticKind::PointerAdd: {
      std::optional<unsigned> width = getBitWidth(expression.getType());
      if (!width || *width == 0)
        return fail(expression, "pointer_add has an unsupported result type");
      std::optional<z3::expr> pointer =
          requireUnsignedBitVector(expression, 0, *width);
      std::optional<z3::expr> offset =
          requireUnsignedBitVector(expression, 1, *width);
      if (!pointer || !offset)
        return std::nullopt;
      return *pointer + *offset;
    }
    case TensorSemanticKind::SignedMultiplyHigh:
    case TensorSemanticKind::UnsignedMultiplyHigh: {
      std::optional<z3::expr> lhs = requireBitVector(expression, 0);
      std::optional<z3::expr> rhs = requireBitVector(expression, 1);
      if (!lhs || !rhs ||
          lhs->get_sort().bv_size() != rhs->get_sort().bv_size())
        return fail(expression, "multiply-high operand widths differ");
      unsigned width = lhs->get_sort().bv_size();
      z3::expr wideLhs = kind == TensorSemanticKind::SignedMultiplyHigh
                             ? z3::sext(*lhs, width)
                             : z3::zext(*lhs, width);
      z3::expr wideRhs = kind == TensorSemanticKind::SignedMultiplyHigh
                             ? z3::sext(*rhs, width)
                             : z3::zext(*rhs, width);
      z3::expr high = (wideLhs * wideRhs).extract(2 * width - 1, width);
      if (getBitWidth(expression.getType()) == 1)
        return high == context.bv_val(1, 1);
      return high;
    }
    case TensorSemanticKind::Equal: {
      std::optional<z3::expr> lhs = operand(expression, 0);
      std::optional<z3::expr> rhs = operand(expression, 1);
      if (!lhs || !rhs || !z3::eq(lhs->get_sort(), rhs->get_sort()))
        return fail(expression, "comparison operand sorts differ");
      return *lhs == *rhs;
    }
    case TensorSemanticKind::SignedLessThan:
    case TensorSemanticKind::UnsignedLessThan: {
      std::optional<z3::expr> lhs = requireBitVector(expression, 0);
      std::optional<z3::expr> rhs = requireBitVector(expression, 1);
      if (!lhs || !rhs || !z3::eq(lhs->get_sort(), rhs->get_sort()))
        return fail(expression, "ordered comparison operand sorts differ");
      if (kind == TensorSemanticKind::SignedLessThan)
        return *lhs < *rhs;
      return z3::ult(*lhs, *rhs);
    }
    case TensorSemanticKind::Select: {
      std::optional<z3::expr> condition = requireBool(expression, 0);
      std::optional<z3::expr> trueValue = operand(expression, 1);
      std::optional<z3::expr> falseValue = operand(expression, 2);
      if (!condition || !trueValue || !falseValue ||
          !z3::eq(trueValue->get_sort(), falseValue->get_sort()))
        return fail(expression, "select operands are not type-compatible");
      return z3::ite(*condition, *trueValue, *falseValue);
    }
    case TensorSemanticKind::ZeroExtend:
    case TensorSemanticKind::SignExtend:
    case TensorSemanticKind::Truncate: {
      std::optional<z3::expr> input = operand(expression, 0);
      std::optional<unsigned> width = getBitWidth(expression.getType());
      if (!input || !width || *width == 0)
        return fail(expression, "integer cast has an unsupported result type");
      if (input->is_bool()) {
        if (*width == 1)
          return input;
        if (kind == TensorSemanticKind::Truncate)
          return fail(expression, "truncate widens its Boolean operand");
        z3::expr zero = context.bv_val(0, *width);
        z3::expr one = kind == TensorSemanticKind::ZeroExtend
                           ? context.bv_val(1, *width)
                           : ~context.bv_val(0, *width);
        return z3::ite(*input, one, zero);
      }
      if (!input->is_bv())
        return fail(expression, "integer cast expects Bool or bit-vector");
      unsigned inputWidth = input->get_sort().bv_size();
      if (kind == TensorSemanticKind::Truncate) {
        if (*width > inputWidth)
          return fail(expression, "truncate widens its operand");
        if (*width == 1)
          return input->extract(0, 0) == context.bv_val(1, 1);
        return input->extract(*width - 1, 0);
      }
      if (*width < inputWidth)
        return fail(expression, "extension narrows its operand");
      if (*width == inputWidth)
        return input;
      return kind == TensorSemanticKind::ZeroExtend
                 ? std::optional<z3::expr>(
                       z3::zext(*input, *width - inputWidth))
                 : std::optional<z3::expr>(
                       z3::sext(*input, *width - inputWidth));
    }
    case TensorSemanticKind::ApplyUnary: {
      auto payload = dyn_cast_or_null<DictionaryAttr>(expression.getPayload());
      auto role =
          payload ? dyn_cast_or_null<StringAttr>(payload.get("semantic_role"))
                  : StringAttr{};
      if (!role || role.getValue() != "shift_amount_valid")
        return fail(expression, "unsupported unary semantic primitive");
      std::optional<z3::expr> amount = requireBitVector(expression, 0);
      std::optional<unsigned> width =
          getBitWidth(expression.getOperands().front().getType());
      if (!amount || !width || *width == 0)
        return fail(expression, "invalid shift-amount predicate");
      return z3::ult(*amount, context.bv_val(static_cast<uint64_t>(*width),
                                             amount->get_sort().bv_size()));
    }
    default:
      return fail(expression, (llvm::Twine("unsupported semantic kind #") +
                               llvm::Twine(static_cast<unsigned>(kind)))
                                  .str());
    }
  }

  z3::context &context;
  TranslationCache &translated;
  AtomCache &atoms;
  UninterpretedFunctionCache &uninterpretedFunctions;
  std::string error;
};

} // namespace

class Z3SemanticSolver::Impl {
public:
  explicit Impl(unsigned timeoutMilliseconds,
                unsigned maxQueriesPerWorkerContext,
                unsigned retryTimeoutMilliseconds,
                unsigned bitBlastTimeoutMilliseconds,
                unsigned maxBitBlastWorkers,
                unsigned rlimit, bool abstractNonlinearProducts)
      : timeoutMilliseconds(timeoutMilliseconds),
        maxQueriesPerWorkerContext(
            std::max(1u, maxQueriesPerWorkerContext)),
        retryTimeoutMilliseconds(retryTimeoutMilliseconds),
        bitBlastTimeoutMilliseconds(bitBlastTimeoutMilliseconds),
        maxBitBlastWorkers(std::max(1u, maxBitBlastWorkers)),
        rlimitLimit(rlimit),
        abstractNonlinearProducts(abstractNonlinearProducts) {}

  // Deterministic (rlimit) mode constants: the rlimit budget is the sole
  // deciding authority and the wall clock is only a generous safety net, so
  // query outcomes are load-independent and byte-reproducible.
  static constexpr unsigned kRlimitSafetyWallMs = 3600000;
  static constexpr unsigned kRetryRlimitFactor = 8;
  static constexpr unsigned kFallbackRlimitFactor = 16;

  SemanticProofResult compare(const TensorDenotation &lhs,
                              const TensorDenotation &rhs) const {
    ++queries;
    SemanticProofResult result;
    if (!lhs.isValid() || !rhs.isValid()) {
      ++unknown;
      ++unsupported;
      result.reason = "Z3 proof requires complete Value and Valid denotations";
      return result;
    }
    if (!sameNonValueDomains(lhs, rhs)) {
      ++unknown;
      ++unsupported;
      result.reason =
          "Z3 fallback does not replace shape/index/layout/state proofs";
      return result;
    }

    // Offline proof classifies independent pairs in parallel. Z3 contexts are
    // not shared across threads, so retain one incremental context/solver/cache
    // per worker instead of serializing the whole stage behind a global mutex.
    std::shared_ptr<WorkerState> worker = acquireWorker();
    struct QueryCompletion {
      WorkerState &worker;
      ~QueryCompletion() { ++worker.completedQueries; }
    } queryCompletion{*worker};
    ExpressionTranslator translator(worker->context, worker->translated,
                                    worker->atoms,
                                    worker->uninterpretedFunctions);
    std::optional<z3::expr> lhsValid = translator.translate(lhs.defined);
    std::optional<z3::expr> rhsValid = translator.translate(rhs.defined);
    if (!lhsValid || !rhsValid || !lhsValid->is_bool() ||
        !rhsValid->is_bool()) {
      ++unknown;
      ++unsupported;
      result.reason =
          "Z3 translation unsupported: " + translator.getError().str();
      trimTranslationCache(*worker);
      return result;
    }

    std::string lastCounterexampleModel;
    std::string lastUnknownReason;
    // Diagnostic: when TG_Z3_DUMP_SMT2_DIR is set, write the SMT form of any
    // query that ends unknown, so offline analysis can inspect the exact
    // formula shape (uninterpreted functions, quantifiers, arithmetic mix).
    auto dumpUnknownFormula = [&](const z3::expr &formula) {
      const char *dumpDir = ::getenv("TG_Z3_DUMP_SMT2_DIR");
      if (!dumpDir)
        return;
      static std::atomic<unsigned> dumpCount{0};
      unsigned dumpLimit = 8;
      if (const char *limitText = ::getenv("TG_Z3_DUMP_SMT2_MAX"))
        dumpLimit = (unsigned)strtoul(limitText, nullptr, 10);
      unsigned dumpIndex = dumpCount.fetch_add(1);
      if (dumpIndex >= dumpLimit)
        return;
      std::string path = (llvm::Twine(dumpDir) + "/unk_" +
                          llvm::Twine(dumpIndex) + ".smt2")
                             .str();
      std::ofstream stream(path, std::ios::binary | std::ios::trunc);
      if (!stream)
        return;
      stream << ";; unknown reason: " << lastUnknownReason << "\n";
      stream << Z3_ast_to_string(worker->context, formula) << "\n";
      stream.close();
      llvm::errs() << "[TG_Z3_DUMP] wrote " << path << " reason="
                   << lastUnknownReason << "\n";
      llvm::errs().flush();
      int exitCode = 0;
      if (const char *exitText = ::getenv("TG_Z3_DUMP_SMT2_EXIT"))
        exitCode = (int)strtol(exitText, nullptr, 10);
      if (exitCode && dumpCount.load() >= dumpLimit) {
        llvm::errs() << "[TG_Z3_DUMP] dump limit reached, _Exit(" << exitCode
                     << ")\n";
        llvm::errs().flush();
        std::_Exit(exitCode);
      }
    };
    // Determinism bisect: env-gated per-query log. Each solver rung records a
    // stable FNV-1a hash of its exact input formula (the simplified assumption
    // handed to Z3) together with the worker identity and the rung outcome, so
    // two runs can be grouped by hash: identical hashes with different
    // outcomes prove in-process Z3 nondeterminism on identical formulas,
    // while differing hashes for the same probe expose translation impurity.
    // Zero overhead when TG_Z3_QUERY_LOG is unset.
    auto logQuery = [&](WorkerState &w, char rung, const z3::expr &formula,
                        z3::check_result status) {
      static std::ofstream queryLog(::getenv("TG_Z3_QUERY_LOG")
                                        ? ::getenv("TG_Z3_QUERY_LOG")
                                        : "",
                                    std::ios::app | std::ios::binary);
      if (!queryLog.is_open())
        return;
      static std::mutex queryLogMutex;
      const std::string text = Z3_ast_to_string(w.context, formula);
      uint64_t hash = 1469598103934665603ull;
      for (char c : text) {
        hash ^= static_cast<unsigned char>(c);
        hash *= 1099511628211ull;
      }
      const std::lock_guard<std::mutex> guard(queryLogMutex);
      queryLog << "R=" << rung << " H=" << hash
               << " W=" << reinterpret_cast<uintptr_t>(&w)
               << " T=" << std::hash<std::thread::id>{}(
                             std::this_thread::get_id())
               << " S=" << static_cast<int>(status) << "\n";
      queryLog.flush();
    };
    auto check = [&](const z3::expr &condition) {
      z3::expr simplified = condition.simplify();
      z3::expr assumptions[] = {simplified};
      z3::check_result status = worker->solver.check(1, assumptions);
      logQuery(*worker, 'P', simplified, status);
      if (status == z3::sat)
        lastCounterexampleModel = worker->solver.get_model().to_string();
      if (status == z3::unknown)
        lastUnknownReason = worker->solver.reason_unknown();
      if (status != z3::unknown)
        return status;
      bool retryableUnknown =
          lastUnknownReason.find("timeout") != std::string::npos ||
          lastUnknownReason == "canceled" || lastUnknownReason == "incomplete" ||
          (rlimitLimit != 0 &&
           lastUnknownReason.find("resource") != std::string::npos);
      if (!retryableUnknown) {
        dumpUnknownFormula(simplified);
        return status;
      }

      if (abstractNonlinearProducts &&
          proveAfterAbstractingProducts(simplified))
        return z3::unsat;

      if (retryTimeoutMilliseconds > timeoutMilliseconds || rlimitLimit != 0) {
        ++retryChecks;
        z3::params retryParameters(worker->context);
        if (rlimitLimit != 0) {
          retryParameters.set("rlimit", rlimitLimit * kRetryRlimitFactor);
          retryParameters.set("timeout", kRlimitSafetyWallMs);
        } else {
          retryParameters.set("timeout", retryTimeoutMilliseconds);
        }
        worker->solver.set(retryParameters);
        status = worker->solver.check(1, assumptions);
        logQuery(*worker, 'R', simplified, status);
        if (status == z3::unsat)
          ++retryUnsatChecks;
        else if (status == z3::sat) {
          ++retrySatChecks;
          lastCounterexampleModel = worker->solver.get_model().to_string();
        } else {
          ++retryUnknown;
          lastUnknownReason = worker->solver.reason_unknown();
        }
        z3::params primaryParameters(worker->context);
        if (rlimitLimit != 0) {
          primaryParameters.set("rlimit", rlimitLimit);
          primaryParameters.set("timeout", kRlimitSafetyWallMs);
        } else {
          primaryParameters.set("timeout", timeoutMilliseconds);
        }
        worker->solver.set(primaryParameters);
      }

      // In rlimit mode the wall-clock flag is typically left at zero; the
      // rung still applies because the retryable-unknown ladder above is
      // driven by the rlimit budget rather than the wall clock.
      if (status == z3::unknown &&
          (bitBlastTimeoutMilliseconds != 0 || rlimitLimit != 0) &&
          (lastUnknownReason.find("timeout") != std::string::npos ||
           lastUnknownReason == "canceled" ||
           (rlimitLimit != 0 &&
            lastUnknownReason.find("resource") != std::string::npos))) {
        // Bit-blasting cannot eliminate uninterpreted functions; those
        // queries burn the full fallback budget here for nothing before
        // the qfaufbv rung (which exists for exactly that fragment) ever
        // runs.  Skip the rung when the simplified formula applies one.
        bool mentionsUninterpretedFunction = false;
        {
          SmallVector<z3::expr, 32> pendingCheck{simplified};
          while (!pendingCheck.empty() && !mentionsUninterpretedFunction) {
            z3::expr current = pendingCheck.pop_back_val();
            if (current.is_app()) {
              if (current.num_args() > 0 &&
                  current.decl().decl_kind() == Z3_OP_UNINTERPRETED)
                mentionsUninterpretedFunction = true;
              for (unsigned argumentIndex = 0;
                   argumentIndex < current.num_args(); ++argumentIndex)
                pendingCheck.push_back(current.arg(argumentIndex));
            }
          }
        }
        if (!mentionsUninterpretedFunction) {
        acquireBitBlastWorker();
        auto releaseBitBlastWorkerOnExit =
            llvm::make_scope_exit([&] { releaseBitBlastWorker(); });
        ++bitBlastChecks;
        // Z3's rlimit counter is cumulative per context: the primary and
        // retry rungs above have already spent their budgets on the worker
        // context, so a tactic solver built there starts deep in the red and
        // cancels on formulas it could otherwise decide.  Translate the
        // simplified formula into a fresh context so this fallback rung
        // receives its full budget.
        z3::context fallbackContext;
        z3::expr fallbackFormula = z3::to_expr(
            fallbackContext,
            Z3_translate(worker->context, simplified, fallbackContext));
        z3::tactic pipeline =
            z3::tactic(fallbackContext, "simplify") &
            z3::tactic(fallbackContext, "bit-blast") &
            z3::tactic(fallbackContext, "sat");
        z3::solver bitBlastSolver = pipeline.mk_solver();
        z3::params parameters(fallbackContext);
        if (rlimitLimit != 0) {
          parameters.set("rlimit",
                         rlimitLimit * kFallbackRlimitFactor);
          parameters.set("timeout", kRlimitSafetyWallMs);
        } else {
          parameters.set("timeout", bitBlastTimeoutMilliseconds);
        }
        bitBlastSolver.set(parameters);
        bitBlastSolver.add(fallbackFormula);
        status = bitBlastSolver.check();
        if (status == z3::unsat)
          ++bitBlastUnsatChecks;
        else if (status == z3::sat) {
          ++bitBlastSatChecks;
          lastCounterexampleModel = bitBlastSolver.get_model().to_string();
        } else {
          ++bitBlastUnknown;
          lastUnknownReason = bitBlastSolver.reason_unknown();
        }
        }
      }

      // The regular solver can report "incomplete" for formulas in the
      // quantifier-free AUF+BV fragment.  This is common for semantic
      // denotations containing MemoryRead/MemoryValid uninterpreted
      // functions: plain bit-blasting cannot eliminate those functions, but
      // Z3's dedicated qfaufbv tactic can decide the same formula.  Run it
      // for every remaining unknown result, including incomplete results, so
      // the offline proof stage does not leave a resolvable pair pending.
      if (status == z3::unknown) {
        acquireBitBlastWorker();
        auto releaseQfaufbvWorkerOnExit =
            llvm::make_scope_exit([&] { releaseBitBlastWorker(); });
        // Same fresh-context rationale as the bit-blast rung above: the
        // shared worker context has already consumed the primary/retry
        // budgets, which would starve this decisive tactic on exactly the
        // borderline formulas it exists for.
        z3::context fallbackContext;
        z3::expr fallbackFormula = z3::to_expr(
            fallbackContext,
            Z3_translate(worker->context, simplified, fallbackContext));
        z3::tactic qfaufbv(fallbackContext, "qfaufbv");
        z3::solver qfaufbvSolver = qfaufbv.mk_solver();
        z3::params parameters(fallbackContext);
        unsigned qfaufbvTimeoutMilliseconds = std::max(
            timeoutMilliseconds,
            std::max(retryTimeoutMilliseconds, bitBlastTimeoutMilliseconds));
        if (rlimitLimit != 0) {
          parameters.set("rlimit", rlimitLimit * kFallbackRlimitFactor);
          parameters.set("timeout", kRlimitSafetyWallMs);
        } else {
          parameters.set("timeout", qfaufbvTimeoutMilliseconds);
        }
        qfaufbvSolver.set(parameters);
        qfaufbvSolver.add(fallbackFormula);
        status = qfaufbvSolver.check();
        if (status == z3::sat) {
          lastCounterexampleModel = qfaufbvSolver.get_model().to_string();
        } else if (status == z3::unknown) {
          lastUnknownReason = qfaufbvSolver.reason_unknown();
          dumpUnknownFormula(simplified);
        }
      }
      return status;
    };
    auto makeProved = [&](StringRef step, StringRef reason) {
      ++proved;
      SemanticEquivalenceProof proof;
      proof.proofBackend = kProofBackendName.str();
      proof.lhs = lhs;
      proof.rhs = rhs;
      proof.verifiedDomains = getVerifiedDomains(lhs);
      proof.steps.push_back(
          SemanticProofStep{step.str(), lhs.value, rhs.value});
      SemanticProofResult provedResult;
      provedResult.status = SemanticProofStatus::Proved;
      provedResult.proof = std::move(proof);
      provedResult.reason = reason.str();
      trimTranslationCache(*worker);
      return provedResult;
    };
    auto makeRefuted = [&](StringRef reason) {
      ++refuted;
      SemanticProofResult refutedResult;
      refutedResult.status = SemanticProofStatus::Refuted;
      std::string model = lastCounterexampleModel;
      constexpr size_t kMaximumModelCharacters = 2048;
      if (model.size() > kMaximumModelCharacters)
        model.resize(kMaximumModelCharacters);
      refutedResult.reason = reason.str() + ": " + model;
      trimTranslationCache(*worker);
      return refutedResult;
    };
    auto makeUnknown = [&]() {
      ++unknown;
      std::string reason = lastUnknownReason;
      // Z3 4.8 reports a per-check timeout as "canceled" while newer builds
      // may report "timeout". This backend never calls Z3_interrupt, so both
      // spellings describe the configured solver timeout here.
      if (reason.find("timeout") != std::string::npos || reason == "canceled")
        ++timedOut;
      else
        ++otherUnknown;
      SemanticProofResult unknownResult;
      unknownResult.reason = "Z3 returned unknown: " + reason;
      trimTranslationCache(*worker);
      return unknownResult;
    };

    // Definedness is observable even when the value expression itself uses a
    // semantic kind outside the current BV translator.  Prove/refute this
    // domain first, and translate Value only when a jointly defined model
    // exists.
    if (!lhs.defined.structurallyEquals(rhs.defined)) {
      z3::expr validityDifference = (*lhsValid != *rhsValid).simplify();
      if (!validityDifference.is_false()) {
        z3::check_result validityStatus = check(validityDifference);
        if (validityStatus == z3::sat) {
          if (validityDifference.is_true())
            ++simplifierRefuted;
          return makeRefuted("Z3 found a definedness counterexample");
        }
        if (validityStatus == z3::unknown)
          return makeUnknown();
      }
    }
    std::optional<bool> literalValidity = getBooleanLiteral(lhs.defined);
    if (literalValidity && !*literalValidity)
      return makeProved("z3-unsat-defined-domain",
                        "Z3 proved both denotations are never defined");
    if (!literalValidity || !*literalValidity) {
      z3::expr jointlyDefined = (*lhsValid && *rhsValid).simplify();
      if (jointlyDefined.is_false()) {
        ++simplifierProved;
        return makeProved("z3-simplified-unobservable-domain",
                          "Z3 simplifier proved both denotations are never "
                          "jointly defined");
      }
      if (!jointlyDefined.is_true()) {
        z3::check_result observableStatus = check(jointlyDefined);
        if (observableStatus == z3::unsat)
          return makeProved("z3-unsat-defined-domain",
                            "Z3 proved both denotations are never defined");
        if (observableStatus == z3::unknown)
          return makeUnknown();
      }
    }

    std::optional<z3::expr> lhsValue = translator.translate(lhs.value);
    std::optional<z3::expr> rhsValue = translator.translate(rhs.value);
    if (!lhsValue || !rhsValue ||
        !z3::eq(lhsValue->get_sort(), rhsValue->get_sort())) {
      ++unknown;
      ++unsupported;
      result.reason =
          "Z3 translation unsupported: " + translator.getError().str();
      trimTranslationCache(*worker);
      return result;
    }

    z3::expr inequivalent =
        (*lhsValid != *rhsValid) ||
        (*lhsValid && *rhsValid && (*lhsValue != *rhsValue));
    z3::expr simplifiedInequality = inequivalent.simplify();
    if (simplifiedInequality.is_false()) {
      ++simplifierProved;
      return makeProved("z3-simplified-semantic-inequality",
                        "Z3 simplifier reduced semantic inequality to false");
    }
    // Polynomial normal-form fast path: a pure +/-/* value difference that
    // normalizes to the zero polynomial modulo 2^W is a genuine algebraic
    // identity.  Bit-vector SAT engines cannot decide such identities in
    // practice when the operand trees differ, so decide them exactly here.
    {
      unsigned valueWidth = lhsValue->get_sort().is_bv()
                                ? lhsValue->get_sort().bv_size()
                                : 0;
      if (valueWidth > 0 && valueWidth <= 64) {
        PolynomialBuilder builder{worker->context, valueWidth,
                                  valueWidth >= 64
                                      ? ~0ull
                                      : ((1ull << valueWidth) - 1)};
        std::optional<bool> identicallyFalse =
            builder.evaluateTruth(simplifiedInequality);
        if (identicallyFalse && !*identicallyFalse) {
          ++polyNormalFormProved;
          return makeProved(
              "poly-normal-form-zero-difference",
              "value difference normalizes to the zero polynomial");
        }
      }
    }
    z3::check_result status = check(simplifiedInequality);
    if (status == z3::unsat)
      return makeProved("z3-unsat-semantic-inequality",
                        "Z3 proved semantic inequality unsatisfiable");
    if (status == z3::sat) {
      if (simplifiedInequality.is_true())
        ++simplifierRefuted;
      return makeRefuted("Z3 found a value counterexample");
    }

    // Variable shifts combined with nonlinear arithmetic are difficult for a
    // monolithic QF_BV query.  When both denotations share a conjunctive
    // shift-validity predicate, its amount has the exact finite domain
    // [0, bitwidth).  Splitting that domain is complete and remains generic:
    // SAT in any branch is a counterexample, while UNSAT in every branch is a
    // proof.  This fallback runs only after the configured SMT/tactic retries
    // have timed out.
    if (lhs.defined.structurallyEquals(rhs.defined) &&
        (lastUnknownReason.find("timeout") != std::string::npos ||
         lastUnknownReason == "canceled" ||
         (rlimitLimit != 0 &&
          lastUnknownReason.find("resource") != std::string::npos))) {
      SmallVector<TensorSemanticExpr, 2> shiftAmounts;
      collectConjunctiveShiftAmounts(lhs.defined, shiftAmounts);
      const unsigned branchTimeoutMilliseconds = std::max(
          1000u, std::max(timeoutMilliseconds, retryTimeoutMilliseconds));
      for (const TensorSemanticExpr &amount : shiftAmounts) {
        std::optional<unsigned> width = getBitWidth(amount.getType());
        std::optional<z3::expr> translatedAmount = translator.translate(amount);
        if (!width || *width == 0 || *width > 128 || !translatedAmount ||
            !translatedAmount->is_bv())
          continue;

        z3::params branchParameters(worker->context);
        if (rlimitLimit != 0) {
          branchParameters.set("rlimit", rlimitLimit * kFallbackRlimitFactor);
          branchParameters.set("timeout", kRlimitSafetyWallMs);
        } else {
          branchParameters.set("timeout", branchTimeoutMilliseconds);
        }
        worker->solver.set(branchParameters);
        bool allBranchesUnsat = true;
        for (uint64_t value = 0; value < *width; ++value) {
          ++finiteShiftDomainChecks;
          z3::expr branch =
              (*translatedAmount ==
               worker->context.bv_val(value,
                                      translatedAmount->get_sort().bv_size()))
                  .simplify();
          z3::expr assumptions[] = {simplifiedInequality, branch};
          z3::check_result branchStatus =
              worker->solver.check(2, assumptions);
          if (branchStatus == z3::sat) {
            ++finiteShiftDomainSatChecks;
            lastCounterexampleModel = worker->solver.get_model().to_string();
            z3::params primaryParameters(worker->context);
            if (rlimitLimit != 0) {
              primaryParameters.set("rlimit", rlimitLimit);
              primaryParameters.set("timeout", kRlimitSafetyWallMs);
            } else {
              primaryParameters.set("timeout", timeoutMilliseconds);
            }
            worker->solver.set(primaryParameters);
            return makeRefuted(
                "Z3 found a counterexample after finite shift-domain split");
          }
          if (branchStatus == z3::unsat) {
            ++finiteShiftDomainUnsatChecks;
            continue;
          }
          ++finiteShiftDomainUnknownChecks;
          lastUnknownReason = worker->solver.reason_unknown();
          allBranchesUnsat = false;
        }
        z3::params primaryParameters(worker->context);
        if (rlimitLimit != 0) {
          primaryParameters.set("rlimit", rlimitLimit);
          primaryParameters.set("timeout", kRlimitSafetyWallMs);
        } else {
          primaryParameters.set("timeout", timeoutMilliseconds);
        }
        worker->solver.set(primaryParameters);
        if (allBranchesUnsat)
          return makeProved(
              "z3-finite-shift-domain-unsat",
              "Z3 proved every valid finite shift-amount branch unsatisfiable");
      }
    }
    return makeUnknown();
  }

  bool proveAfterAbstractingProducts(const z3::expr &formula) const {
    z3::context &context = formula.ctx();
    z3::params normalize(context);
    normalize.set("som", true);
    z3::expr normalized = formula.simplify(normalize);
    z3::expr_vector products(context);
    z3::expr_vector variables(context);
    llvm::DenseSet<Z3_ast> visited;
    SmallVector<z3::expr, 32> work{normalized};
    while (!work.empty()) {
      z3::expr term = work.pop_back_val();
      if (!term.is_app() || !visited.insert(term).second)
        continue;
      if (term.decl().decl_kind() == Z3_OP_BMUL) {
        unsigned symbolicFactors = 0;
        for (unsigned index = 0; index < term.num_args(); ++index)
          symbolicFactors += !term.arg(index).is_numeral();
        if (symbolicFactors > 1) {
          products.push_back(term);
          variables.push_back(z3::to_expr(
              context,
              Z3_mk_fresh_const(context, "ags_product", term.get_sort())));
          continue;
        }
      }
      for (unsigned index = 0; index < term.num_args(); ++index)
        work.push_back(term.arg(index));
    }
    if (products.empty())
      return false;

    // Independent variables include every valuation of the original products.
    // An UNSAT abstraction certifies the original formula; a SAT abstraction
    // can have spurious models and must fall through to the exact solver.
    z3::expr abstracted = normalized.substitute(products, variables);
    z3::context abstractContext;
    z3::expr translated = z3::to_expr(
        abstractContext, Z3_translate(context, abstracted, abstractContext));
    z3::tactic tactic(abstractContext, "qfbv");
    z3::solver solver = tactic.mk_solver();
    z3::params parameters(abstractContext);
    if (rlimitLimit != 0) {
      parameters.set("rlimit", std::min(rlimitLimit, 250000u) *
                                    kRetryRlimitFactor);
      parameters.set("timeout", kRlimitSafetyWallMs);
    } else {
      parameters.set("timeout", timeoutMilliseconds);
    }
    solver.set(parameters);
    solver.add(translated);
    return solver.check() == z3::unsat;
  }

  struct WorkerState {
    explicit WorkerState(unsigned timeoutMilliseconds,
                         unsigned rlimitLimit)
        : solver(context) {
      z3::params parameters(context);
      if (rlimitLimit != 0) {
        // Deterministic mode: the rlimit budget decides the query and the
        // wall clock is only a generous safety net.
        parameters.set("rlimit", rlimitLimit);
        parameters.set("timeout", kRlimitSafetyWallMs);
      } else {
        parameters.set("timeout", timeoutMilliseconds);
      }
      solver.set(parameters);
    }

    z3::context context;
    z3::solver solver;
    TranslationCache translated;
    AtomCache atoms;
    UninterpretedFunctionCache uninterpretedFunctions;
    unsigned completedQueries = 0;
  };

  void acquireBitBlastWorker() const {
    std::unique_lock<std::mutex> lock(bitBlastPoolMutex);
    bitBlastPoolCondition.wait(
        lock, [&] { return activeBitBlastWorkers < maxBitBlastWorkers; });
    ++activeBitBlastWorkers;
  }

  void releaseBitBlastWorker() const {
    {
      std::lock_guard<std::mutex> lock(bitBlastPoolMutex);
      --activeBitBlastWorkers;
    }
    bitBlastPoolCondition.notify_one();
  }

  std::shared_ptr<WorkerState> acquireWorker() const {
    std::lock_guard<std::mutex> lock(workerPoolMutex);
    // Z3 contexts retain internal AST and solver state even after the C++
    // expression cache is cleared.  A context that serves an unbounded stream
    // of unrelated offline candidates therefore grows in memory and makes
    // later, otherwise cheap queries hit their timeout.  Retire idle workers
    // after a bounded number of queries; the pool still contains at most the
    // proof-stage concurrency, while new workers start from a clean context.
    for (auto worker = workers.begin(); worker != workers.end();) {
      if (worker->use_count() == 1 &&
          (*worker)->completedQueries >= maxQueriesPerWorkerContext) {
        worker = workers.erase(worker);
        ++workerContextRecycles;
      } else {
        ++worker;
      }
    }
    for (const std::shared_ptr<WorkerState> &worker : workers)
      if (worker.use_count() == 1)
        return worker;
    std::shared_ptr<WorkerState> worker =
        std::make_shared<WorkerState>(timeoutMilliseconds, rlimitLimit);
    workers.push_back(worker);
    ++workerContextCreations;
    return worker;
  }

  static void trimTranslationCache(WorkerState &worker) {
    // Retaining translations makes repeated denotations cheap while bounding
    // the extra proof memory independently of universe size.  Entries own the
    // semantic nodes they key, so allocator address reuse cannot alias a later
    // expression to an obsolete Z3 AST.
    constexpr size_t kMaximumCachedExpressions = 65536;
    if (worker.translated.size() <= kMaximumCachedExpressions)
      return;
    worker.translated.clear();
    worker.atoms.clear();
  }

  Z3SemanticSolverStatistics getStatistics() const {
    std::lock_guard<std::mutex> lock(workerPoolMutex);
    return Z3SemanticSolverStatistics{
        queries.load(),          proved.load(),      refuted.load(),
        unknown.load(),          unsupported.load(), timedOut.load(),
        otherUnknown.load(),     simplifierProved.load(),
        simplifierRefuted.load(), retryChecks.load(),
        retryUnsatChecks.load(),  retrySatChecks.load(),
        retryUnknown.load(),      bitBlastChecks.load(),
        bitBlastUnsatChecks.load(), bitBlastSatChecks.load(),
        bitBlastUnknown.load(),
        finiteShiftDomainChecks.load(),
        finiteShiftDomainUnsatChecks.load(),
        finiteShiftDomainSatChecks.load(),
        finiteShiftDomainUnknownChecks.load(), workers.size(),
        workerContextCreations.load(),
        workerContextRecycles.load()};
  }

  const unsigned timeoutMilliseconds;
  const unsigned maxQueriesPerWorkerContext;
  const unsigned retryTimeoutMilliseconds;
  const unsigned bitBlastTimeoutMilliseconds;
  const unsigned maxBitBlastWorkers;
  const unsigned rlimitLimit;
  const bool abstractNonlinearProducts;
  mutable std::mutex bitBlastPoolMutex;
  mutable std::condition_variable bitBlastPoolCondition;
  mutable unsigned activeBitBlastWorkers = 0;
  mutable std::mutex workerPoolMutex;
  mutable std::vector<std::shared_ptr<WorkerState>> workers;
  mutable std::atomic<uint64_t> queries{0};
  mutable std::atomic<uint64_t> proved{0};
  mutable std::atomic<uint64_t> refuted{0};
  mutable std::atomic<uint64_t> unknown{0};
  mutable std::atomic<uint64_t> unsupported{0};
  mutable std::atomic<uint64_t> timedOut{0};
  mutable std::atomic<uint64_t> otherUnknown{0};
  mutable std::atomic<uint64_t> simplifierProved{0};
  mutable std::atomic<uint64_t> simplifierRefuted{0};
  mutable std::atomic<uint64_t> polyNormalFormProved{0};
  mutable std::atomic<uint64_t> retryChecks{0};
  mutable std::atomic<uint64_t> retryUnsatChecks{0};
  mutable std::atomic<uint64_t> retrySatChecks{0};
  mutable std::atomic<uint64_t> retryUnknown{0};
  mutable std::atomic<uint64_t> bitBlastChecks{0};
  mutable std::atomic<uint64_t> bitBlastUnsatChecks{0};
  mutable std::atomic<uint64_t> bitBlastSatChecks{0};
  mutable std::atomic<uint64_t> bitBlastUnknown{0};
  mutable std::atomic<uint64_t> finiteShiftDomainChecks{0};
  mutable std::atomic<uint64_t> finiteShiftDomainUnsatChecks{0};
  mutable std::atomic<uint64_t> finiteShiftDomainSatChecks{0};
  mutable std::atomic<uint64_t> finiteShiftDomainUnknownChecks{0};
  mutable std::atomic<uint64_t> workerContextCreations{0};
  mutable std::atomic<uint64_t> workerContextRecycles{0};
};

Z3SemanticSolver::Z3SemanticSolver(unsigned timeoutMilliseconds,
                                   unsigned maxQueriesPerWorkerContext,
                                   unsigned retryTimeoutMilliseconds,
                                   unsigned bitBlastTimeoutMilliseconds,
                                   unsigned maxBitBlastWorkers,
                                   unsigned rlimit,
                                   bool abstractNonlinearProducts)
    : impl(std::make_unique<Impl>(timeoutMilliseconds,
                                  maxQueriesPerWorkerContext,
                                  retryTimeoutMilliseconds,
                                  bitBlastTimeoutMilliseconds,
                                  maxBitBlastWorkers, rlimit,
                                  abstractNonlinearProducts)) {}

Z3SemanticSolver::~Z3SemanticSolver() = default;

StringRef Z3SemanticSolver::getProofBackendName() const {
  return kProofBackendName;
}

SemanticProofResult
Z3SemanticSolver::compareNormalized(const TensorDenotation &lhs,
                                    const TensorDenotation &rhs) const {
  return impl->compare(lhs, rhs);
}

SemanticProofResult
Z3SemanticSolver::replay(const SemanticEquivalenceProof &proof) const {
  SemanticProofResult result;
  if (proof.proofBackend != kProofBackendName) {
    result.reason = "Z3 certificate names a different proof backend";
    return result;
  }
  result = impl->compare(proof.lhs, proof.rhs);
  if (!result.isProved() || !result.proof ||
      result.proof->getStableHash() != proof.getStableHash()) {
    SemanticProofResult failure;
    failure.reason = "Z3 certificate replay did not reproduce its proof hash";
    return failure;
  }
  return result;
}

Z3SemanticSolverStatistics Z3SemanticSolver::getStatistics() const {
  return impl->getStatistics();
}

} // namespace mlir::triton::cfg
