//===- MaterializeSimtScopes.cpp - Materialize local SIMT scopes --------===//
//
// Materialization consumes the immutable SimtAnchorPlan produced by the Route
// Model and creates SSA-safe scope.scope regions.  No per-operation selection
// marker is written or read.  The compatibility pass below only validates that
// an admitted mixed decision already carries its local scope contract.
//
//===----------------------------------------------------------------------===//

#include "AscendModel/Analysis/SimtAnchorAnalysis.h"
#include "AscendModel/Transforms/Passes.h"
#include "AscendModel/Transforms/SimtSelection.h"
#include "ascend/include/Utils/SuperBlockFactor.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <functional>
#include <utility>

namespace mlir {
namespace ascend {

#define GEN_PASS_DEF_MATERIALIZESIMTSCOPESPASS
#include "AscendModel/Transforms/Passes.h.inc"

namespace {

using namespace simt_selection;

static bool isMaterializable(Operation *op) {
  return op->getBlock() && !isa<ModuleOp>(op) &&
         !op->hasTrait<OpTrait::IsIsolatedFromAbove>() &&
         !op->hasTrait<OpTrait::IsTerminator>() &&
         op->getName().getStringRef() != "scope.scope" &&
         op->getName().getStringRef() != "scope.return";
}

/// Wrap one anchor operation and thread all of its SSA results through
/// scope.return.
///
/// Scope regions are not isolated from above, so operands remain legal
/// captures.  Moving only the planned operation keeps SIMD producers and
/// consumers outside the SIMT region.
inline constexpr llvm::StringLiteral kScopeSuperblockFactorAttr =
    "ascend.scope_superblock.factor";

static void setScopeExecutionAttrs(Operation *scopeOp, OpBuilder &builder,
                                   int64_t superblockFactor,
                                   llvm::StringRef vectorMode = "simt") {
  scopeOp->setAttr(kVectorModeAttr, builder.getStringAttr(vectorMode));
  scopeOp->setAttr("outline", builder.getUnitAttr());
  scopeOp->setAttr("noinline", builder.getUnitAttr());
  scopeOp->setAttr(kScopeSuperblockFactorAttr,
                   builder.getI64IntegerAttr(superblockFactor));
}

static LogicalResult wrapAnchorOperation(Operation *op,
                                         int64_t superblockFactor) {
  OpBuilder builder(op);
  OperationState scopeState(op->getLoc(), "scope.scope");
  scopeState.addTypes(op->getResultTypes());
  scopeState.addRegion();
  Operation *scopeOp = builder.create(scopeState);
  setScopeExecutionAttrs(scopeOp, builder, superblockFactor);

  Region &scopeRegion = scopeOp->getRegion(0);
  auto *scopeBody = new Block();
  scopeRegion.push_back(scopeBody);

  SmallVector<Value> originalResults(op->getResults());
  op->moveBefore(scopeBody, scopeBody->end());

  OpBuilder bodyBuilder = OpBuilder::atBlockEnd(scopeBody);
  OperationState returnState(op->getLoc(), "scope.return");
  returnState.addOperands(originalResults);
  Operation *returnOp = bodyBuilder.create(returnState);

  if (scopeOp->getNumResults() != originalResults.size())
    return op->emitError("SIMT scope result count does not match anchor op");

  for (auto [original, replacement] :
       llvm::zip_equal(originalResults, scopeOp->getResults())) {
    original.replaceAllUsesExcept(replacement, returnOp);
  }
  return success();
}

/// Wrap an exact planned operation set and thread only values that escape it.
/// `insertionPoint` lets solve_tril move pure mask setup across the initial
/// loads while keeping those loads outside, matching the hand-written scope.
static LogicalResult wrapAnchorRange(ArrayRef<Operation *> ops,
                                     Operation *insertionPoint,
                                     int64_t superblockFactor,
                                     llvm::StringRef vectorMode = "simt") {
  if (ops.empty())
    return success();
  Block *parent = insertionPoint ? insertionPoint->getBlock() : nullptr;
  if (!parent)
    return failure();

  DenseSet<Operation *> planned;
  for (Operation *op : ops) {
    if (!op || op->getBlock() != parent || !isMaterializable(op))
      return failure();
    planned.insert(op);
  }

  auto isInsideRange = [&](Operation *user) {
    for (Operation *owner = user; owner; owner = owner->getParentOp())
      if (planned.contains(owner))
        return true;
    return false;
  };

  SmallVector<Value> escaping;
  DenseSet<Value> seen;
  for (Operation *op : ops)
    for (Value result : op->getResults())
      for (OpOperand &use : result.getUses())
        if (!isInsideRange(use.getOwner()) && seen.insert(result).second) {
          escaping.push_back(result);
          break;
        }

  OpBuilder builder(insertionPoint);
  OperationState scopeState(insertionPoint->getLoc(), "scope.scope");
  SmallVector<Type> escapingTypes;
  escapingTypes.reserve(escaping.size());
  for (Value value : escaping)
    escapingTypes.push_back(value.getType());
  scopeState.addTypes(escapingTypes);
  scopeState.addRegion();
  Operation *scopeOp = builder.create(scopeState);
  setScopeExecutionAttrs(scopeOp, builder, superblockFactor, vectorMode);

  Region &scopeRegion = scopeOp->getRegion(0);
  auto *scopeBody = new Block();
  scopeRegion.push_back(scopeBody);
  for (Operation *op : ops)
    op->moveBefore(scopeBody, scopeBody->end());

  OpBuilder innerBuilder(scopeBody, scopeBody->begin());
  DenseMap<Value, Value> replacedValues;

  std::function<bool(Value)> shouldCloneIntoScope = [&](Value val) -> bool {
    if (val.getParentBlock() == scopeBody)
      return false;
    Operation *def = val.getDefiningOp();
    if (!def)
      return false;
    llvm::StringRef name = def->getName().getStringRef();
    if (name == "tt.make_range")
      return true;
    if (isa<triton::PointerType>(val.getType()))
      return name == "tt.addptr";
    if (auto t = dyn_cast<RankedTensorType>(val.getType())) {
      if (isa<triton::PointerType>(t.getElementType()))
        return name == "tt.splat" || name == "tt.broadcast" ||
               name == "tt.expand_dims" || name == "tt.addptr";
      if (name == "tt.broadcast" || name == "tt.expand_dims")
        return llvm::any_of(def->getOperands(), shouldCloneIntoScope);
    }
    return false;
  };

  std::function<Value(Value)> cloneRangeOrPointerProducer =
      [&](Value val) -> Value {
    if (val.getParentBlock() == scopeBody)
      return val;
    if (replacedValues.count(val))
      return replacedValues[val];
    Operation *def = val.getDefiningOp();
    if (!def || !shouldCloneIntoScope(val))
      return val;

    SmallVector<Value> newOperands;
    for (Value opnd : def->getOperands()) {
      if (shouldCloneIntoScope(opnd))
        newOperands.push_back(cloneRangeOrPointerProducer(opnd));
      else
        newOperands.push_back(opnd);
    }
    Operation *cloned = innerBuilder.clone(*def);
    for (size_t i = 0; i < newOperands.size(); ++i)
      cloned->setOperand(i, newOperands[i]);
    replacedValues[val] = cloned->getResult(0);
    return cloned->getResult(0);
  };

  for (Operation &innerOp : *scopeBody) {
    for (OpOperand &operand : innerOp.getOpOperands()) {
      Value val = operand.get();
      if (shouldCloneIntoScope(val)) {
        Value cloned = cloneRangeOrPointerProducer(val);
        if (cloned != val)
          operand.set(cloned);
      }
    }
  }

  OpBuilder bodyBuilder = OpBuilder::atBlockEnd(scopeBody);
  OperationState returnState(insertionPoint->getLoc(), "scope.return");
  returnState.addOperands(escaping);
  Operation *returnOp = bodyBuilder.create(returnState);

  if (scopeOp->getNumResults() != escaping.size())
    return failure();
  for (auto [original, replacement] :
       llvm::zip_equal(escaping, scopeOp->getResults())) {
    for (OpOperand &use : llvm::make_early_inc_range(original.getUses()))
      if (use.getOwner() != returnOp && !isInsideRange(use.getOwner()))
        use.set(replacement);
  }
  return success();
}

struct PlannedRange {
  SmallVector<Operation *> operations;
  Operation *insertionPoint = nullptr;
};

static void fuseCoBlockGatherRanges(SmallVector<PlannedRange> &anchorRanges) {
  if (anchorRanges.size() <= 1)
    return;

  DenseMap<Block *, SmallVector<size_t>> blockToRangeIndices;
  for (size_t i = 0; i < anchorRanges.size(); ++i) {
    if (!anchorRanges[i].operations.empty()) {
      Block *block = anchorRanges[i].operations.front()->getBlock();
      blockToRangeIndices[block].push_back(i);
    }
  }

  SmallVector<PlannedRange> fusedRanges;
  DenseSet<size_t> fusedIndices;

  for (auto &[block, indices] : blockToRangeIndices) {
    if (indices.size() <= 1)
      continue;

    PlannedRange fused;
    fused.insertionPoint = anchorRanges[indices.front()].insertionPoint;
    Operation *lastOp = anchorRanges[indices.front()].operations.back();
    llvm::append_range(fused.operations,
                       anchorRanges[indices.front()].operations);

    for (size_t k = 1; k < indices.size(); ++k) {
      PlannedRange &nextRange = anchorRanges[indices[k]];
      for (Operation *op : nextRange.operations) {
        op->moveAfter(lastOp);
        lastOp = op;
        fused.operations.push_back(op);
      }
    }

    for (size_t idx : indices)
      fusedIndices.insert(idx);
    fusedRanges.push_back(std::move(fused));
  }

  if (fusedIndices.empty())
    return;

  SmallVector<PlannedRange> finalRanges;
  for (size_t i = 0; i < anchorRanges.size(); ++i) {
    if (!fusedIndices.contains(i))
      finalRanges.push_back(std::move(anchorRanges[i]));
  }
  llvm::append_range(finalRanges, fusedRanges);
  anchorRanges = std::move(finalRanges);
}

static bool isIntegerIndexLoad(Operation *op) {
  if (!op || op->getName().getStringRef() != "tt.load" ||
      op->getNumResults() == 0)
    return false;
  Type type = op->getResult(0).getType();
  if (auto tensorType = dyn_cast<RankedTensorType>(type))
    type = tensorType.getElementType();
  return isa<IntegerType, IndexType>(type);
}

static bool hasStructuredLoadedIndexTile(Operation *op) {
  bool found = false;
  op->walk([&](Operation *nested) {
    if (nested->getName().getStringRef() != "tt.load" ||
        nested->getNumResults() == 0)
      return;
    auto type = dyn_cast<RankedTensorType>(nested->getResult(0).getType());
    if (type && type.hasStaticShape() && type.getRank() >= 2)
      found = true;
  });
  return found;
}

// Structured Q/dO tiles need the same SIMD scope that a hand-written kernel
// uses. Leaving these block loads in the unscoped parent makes the A5 lowering
// create an unsupported GM-to-UB copy while the local LSE/delta SIMT scope is
// being materialized. The range is bounded by the CSR index load and the
// address chain of the first LSE/delta anchor.
static LogicalResult materializeStructuredSimdScopes(const SimtAnchorPlan &plan) {
  DenseMap<Block *, Operation *> firstSimtAddress;
  for (const SimtAnchorDescriptor &anchor : plan.anchors) {
    if (anchor.scopeOperations.empty())
      continue;
    Operation *first = anchor.scopeOperations.front();
    Block *block = first->getBlock();
    if (!block)
      continue;
    auto it = firstSimtAddress.find(block);
    if (it == firstSimtAddress.end() || first->isBeforeInBlock(it->second))
      firstSimtAddress[block] = first;
  }

  for (auto &[block, simtAddress] : firstSimtAddress) {
    Operation *start = nullptr;
    for (Operation &candidate : *block) {
      if (&candidate == simtAddress)
        break;
      if (isIntegerIndexLoad(&candidate))
        start = &candidate;
    }
    if (!start)
      continue;

    Operation *end = simtAddress->getPrevNode();
    if (!end || !start->isBeforeInBlock(end))
      continue;

    SmallVector<Operation *> operations;
    bool hasTile = false;
    bool inRange = false;
    for (Operation &candidate : *block) {
      if (&candidate == start)
        inRange = true;
      if (!inRange)
        continue;
      operations.push_back(&candidate);
      hasTile |= hasStructuredLoadedIndexTile(&candidate);
      if (&candidate == end)
        break;
    }
    if (operations.empty() || operations.back() != end || !hasTile)
      continue;

    if (failed(wrapAnchorRange(operations, start, /*superblockFactor=*/1,
                               "simd")))
      return failure();
  }
  return success();
}

} // namespace

LogicalResult materializeSimtAnchorPlan(ModuleOp module,
                                        const SimtAnchorPlan &plan,
                                        int64_t superblockFactor) {
  if (!isSupportedSuperBlockFactor(superblockFactor))
    return module.emitError("SIMT scope superblock factor must be one of ")
           << kSupportedSuperBlockFactorsDescription;
  if (failed(materializeStructuredSimdScopes(plan)))
    return failure();
  SmallVector<Operation *> anchorOps;
  SmallVector<PlannedRange> anchorRanges;
  DenseSet<Operation *> coveredByRange;

  for (const SimtAnchorDescriptor &anchor : plan.anchors) {
    Operation *op = anchor.operation;
    if (!anchor.materializable || !op || coveredByRange.contains(op))
      continue;
    if (hasEnclosingVectorMode(op, "simt"))
      continue;

    if (anchor.scopeOperations.size() > 1) {
      for (Operation *rangeOp : anchor.scopeOperations)
        coveredByRange.insert(rangeOp);
      PlannedRange range;
      llvm::append_range(range.operations, anchor.scopeOperations);
      range.insertionPoint = anchor.scopeInsertionPoint;
      anchorRanges.push_back(std::move(range));
      continue;
    }

    if (!isMaterializable(op))
      return op->emitError(
          "SIMT anchor is not materializable as a local scope");
    anchorOps.push_back(op);
  }

  int64_t materialized = 0;
  fuseCoBlockGatherRanges(anchorRanges);
  for (const PlannedRange &range : anchorRanges) {
    if (failed(wrapAnchorRange(range.operations, range.insertionPoint,
                               superblockFactor)))
      return failure();
    ++materialized;
  }
  for (Operation *op : anchorOps) {
    if (failed(wrapAnchorOperation(op, superblockFactor)))
      return failure();
    ++materialized;
  }

  if (materialized == 0)
    return module.emitError(
        "mixed_simd_simt has no materializable local SIMT scope");
  return success();
}

namespace {

static bool containsLocalSimtScope(ModuleOp module) {
  bool found = false;
  module.walk([&](Operation *op) {
    if (op->getName().getStringRef() != "scope.scope")
      return WalkResult::advance();
    auto mode = getVectorMode(op);
    if (!mode || mode.getValue() != "simt")
      return WalkResult::advance();
    found = true;
    return WalkResult::interrupt();
  });
  return found;
}

struct MaterializeSimtScopesPass
    : public impl::MaterializeSimtScopesPassBase<MaterializeSimtScopesPass> {
  using MaterializeSimtScopesPassBase::MaterializeSimtScopesPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (!isMixedModelDecision(module))
      return;
    if (containsLocalSimtScope(module))
      return;
    module.emitError(
        "mixed_simd_simt requires a materialized scope.scope<simt> contract");
    signalPassFailure();
  }
};

} // namespace
} // namespace ascend
} // namespace mlir
