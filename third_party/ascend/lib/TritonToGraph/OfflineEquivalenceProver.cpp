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

#include "TritonToGraph/OfflineEquivalenceProver.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

using namespace mlir;
using namespace mlir::triton::cfg;

namespace {

static llvm::StringRef stringifyStatus(SemanticProofStatus status) {
  switch (status) {
  case SemanticProofStatus::Proved:
    return "proved";
  case SemanticProofStatus::Refuted:
    return "refuted";
  case SemanticProofStatus::Unknown:
    return "unknown";
  }
  llvm_unreachable("unknown semantic proof status");
}

static std::optional<SemanticProofStatus> parseResolvedStatus(StringRef text) {
  if (text == "proved")
    return SemanticProofStatus::Proved;
  if (text == "refuted")
    return SemanticProofStatus::Refuted;
  return std::nullopt;
}

static uint64_t pairKey(unsigned lhs, unsigned rhs) {
  if (lhs > rhs)
    std::swap(lhs, rhs);
  return (static_cast<uint64_t>(lhs) << 32) | rhs;
}

static uint64_t chooseTwo(uint64_t count) {
  return count < 2 ? 0 : count * (count - 1) / 2;
}

template <typename Function>
static void parallelForWork(unsigned count, unsigned requestedJobs,
                            Function &&function) {
  const unsigned jobs = std::min(count, std::max(1u, requestedJobs));
  if (jobs <= 1 || count <= 1) {
    for (unsigned index = 0; index < count; ++index)
      function(index);
    return;
  }

  std::atomic<unsigned> next{0};
  std::vector<std::thread> workers;
  workers.reserve(jobs);
  for (unsigned worker = 0; worker < jobs; ++worker) {
    workers.emplace_back([&] {
      while (true) {
        unsigned index = next.fetch_add(1, std::memory_order_relaxed);
        if (index >= count)
          return;
        function(index);
      }
    });
  }
  for (std::thread &worker : workers)
    worker.join();
}

} // namespace

void OfflineResolvedProofCache::writeJSON(llvm::raw_ostream &output) const {
  llvm::DenseSet<uint64_t> resolvedKeys;
  for (const OfflineSemanticProofPair &pair : pairs)
    if (pair.status != SemanticProofStatus::Unknown)
      resolvedKeys.insert(pairKey(pair.lhsGraphId, pair.rhsGraphId));
  llvm::json::OStream json(output, /*IndentSize=*/2);
  json.object([&] {
    json.attribute("schema_version", 2);
    json.attribute("universe_hash", universeHash);
    json.attribute("graph_count", static_cast<int64_t>(graphCount));
    json.attributeArray("pairs", [&] {
      for (const OfflineSemanticProofPair &pair : pairs) {
        if (pair.status == SemanticProofStatus::Unknown)
          continue;
        json.object([&] {
          json.attribute("lhs_graph_id", static_cast<int64_t>(pair.lhsGraphId));
          json.attribute("rhs_graph_id", static_cast<int64_t>(pair.rhsGraphId));
          json.attribute("lhs_graph_key", pair.lhsGraphKey);
          json.attribute("rhs_graph_key", pair.rhsGraphKey);
          json.attribute("status", stringifyStatus(pair.status));
          if (!pair.proofHash.empty())
            json.attribute("proof_hash", pair.proofHash);
          if (!pair.getProofCertificate().empty())
            json.attribute("proof_certificate", pair.getProofCertificate());
        });
      }
    });
    json.attributeArray("pending_pairs", [&] {
      llvm::DenseSet<uint64_t> emitted;
      for (const OfflinePendingProofPair &pair : pendingPairs) {
        const uint64_t key = pairKey(pair.lhsGraphId, pair.rhsGraphId);
        if (resolvedKeys.contains(key) || !emitted.insert(key).second)
          continue;
        json.object([&] {
          json.attribute("lhs_graph_id", static_cast<int64_t>(pair.lhsGraphId));
          json.attribute("rhs_graph_id", static_cast<int64_t>(pair.rhsGraphId));
          json.attribute("lhs_graph_key", pair.lhsGraphKey);
          json.attribute("rhs_graph_key", pair.rhsGraphKey);
          json.attribute("attempt_count",
                         static_cast<int64_t>(pair.attemptCount));
          if (!pair.lastReason.empty())
            json.attribute("last_reason", pair.lastReason);
          if (!pair.lhsSemanticKey.empty())
            json.attribute("lhs_semantic_key", pair.lhsSemanticKey);
          if (!pair.rhsSemanticKey.empty())
            json.attribute("rhs_semantic_key", pair.rhsSemanticKey);
        });
      }
    });
  });
  output << '\n';
}

std::string OfflineResolvedProofCache::toJSON() const {
  std::string storage;
  llvm::raw_string_ostream stream(storage);
  writeJSON(stream);
  return storage;
}

std::optional<OfflineResolvedProofCache>
OfflineResolvedProofCache::fromJSON(StringRef contents, std::string &error) {
  llvm::Expected<llvm::json::Value> parsed = llvm::json::parse(contents);
  if (!parsed) {
    error = "resolved proof cache is not valid JSON: " +
            llvm::toString(parsed.takeError());
    return std::nullopt;
  }
  llvm::json::Object *object = parsed->getAsObject();
  if (!object) {
    error = "resolved proof cache root must be an object";
    return std::nullopt;
  }
  std::optional<int64_t> schemaVersion = object->getInteger("schema_version");
  std::optional<StringRef> universeHash = object->getString("universe_hash");
  std::optional<int64_t> graphCount = object->getInteger("graph_count");
  llvm::json::Array *pairs = object->getArray("pairs");
  if (!schemaVersion || (*schemaVersion != 1 && *schemaVersion != 2) ||
      !universeHash || !graphCount || *graphCount < 0 || !pairs) {
    error = "resolved proof cache header is incomplete or unsupported";
    return std::nullopt;
  }

  OfflineResolvedProofCache cache;
  cache.universeHash = universeHash->str();
  cache.graphCount = static_cast<uint64_t>(*graphCount);
  cache.pairs.reserve(pairs->size());
  for (const llvm::json::Value &value : *pairs) {
    const llvm::json::Object *pairObject = value.getAsObject();
    if (!pairObject) {
      error = "resolved proof cache pair must be an object";
      return std::nullopt;
    }
    std::optional<int64_t> lhs = pairObject->getInteger("lhs_graph_id");
    std::optional<int64_t> rhs = pairObject->getInteger("rhs_graph_id");
    std::optional<StringRef> lhsKey = pairObject->getString("lhs_graph_key");
    std::optional<StringRef> rhsKey = pairObject->getString("rhs_graph_key");
    std::optional<StringRef> statusText = pairObject->getString("status");
    std::optional<SemanticProofStatus> status =
        statusText ? parseResolvedStatus(*statusText) : std::nullopt;
    if (!lhs || !rhs || *lhs < 0 || *rhs < 0 ||
        static_cast<uint64_t>(*lhs) > std::numeric_limits<unsigned>::max() ||
        static_cast<uint64_t>(*rhs) > std::numeric_limits<unsigned>::max() ||
        !lhsKey || !rhsKey || !status) {
      error = "resolved proof cache pair is incomplete or invalid";
      return std::nullopt;
    }
    OfflineSemanticProofPair pair;
    pair.lhsGraphId = static_cast<unsigned>(*lhs);
    pair.rhsGraphId = static_cast<unsigned>(*rhs);
    pair.lhsGraphKey = lhsKey->str();
    pair.rhsGraphKey = rhsKey->str();
    pair.status = *status;
    if (std::optional<StringRef> proofHash =
            pairObject->getString("proof_hash"))
      pair.proofHash = proofHash->str();
    if (std::optional<StringRef> certificate =
            pairObject->getString("proof_certificate"))
      pair.proofCertificate = certificate->str();
    if (pair.status == SemanticProofStatus::Proved &&
        (pair.proofHash.empty() || pair.proofCertificate.empty())) {
      error = "proved cache pair has no replayable certificate";
      return std::nullopt;
    }
    cache.pairs.push_back(std::move(pair));
  }
  if (*schemaVersion == 2) {
    llvm::json::Array *pendingPairs = object->getArray("pending_pairs");
    if (!pendingPairs) {
      error = "proof-progress cache has no pending pair array";
      return std::nullopt;
    }
    cache.pendingPairs.reserve(pendingPairs->size());
    for (const llvm::json::Value &value : *pendingPairs) {
      const llvm::json::Object *pairObject = value.getAsObject();
      if (!pairObject) {
        error = "pending proof cache pair must be an object";
        return std::nullopt;
      }
      std::optional<int64_t> lhs = pairObject->getInteger("lhs_graph_id");
      std::optional<int64_t> rhs = pairObject->getInteger("rhs_graph_id");
      std::optional<StringRef> lhsKey = pairObject->getString("lhs_graph_key");
      std::optional<StringRef> rhsKey = pairObject->getString("rhs_graph_key");
      std::optional<int64_t> attempts = pairObject->getInteger("attempt_count");
      if (!lhs || !rhs || *lhs < 0 || *rhs < 0 ||
          static_cast<uint64_t>(*lhs) > std::numeric_limits<unsigned>::max() ||
          static_cast<uint64_t>(*rhs) > std::numeric_limits<unsigned>::max() ||
          !lhsKey || !rhsKey || !attempts || *attempts < 0) {
        error = "pending proof cache pair is incomplete or invalid";
        return std::nullopt;
      }
      OfflinePendingProofPair pair;
      pair.lhsGraphId = static_cast<unsigned>(*lhs);
      pair.rhsGraphId = static_cast<unsigned>(*rhs);
      pair.lhsGraphKey = lhsKey->str();
      pair.rhsGraphKey = rhsKey->str();
      pair.attemptCount = static_cast<uint64_t>(*attempts);
      if (std::optional<StringRef> reason =
              pairObject->getString("last_reason"))
        pair.lastReason = reason->str();
      if (std::optional<StringRef> semanticKey =
              pairObject->getString("lhs_semantic_key"))
        pair.lhsSemanticKey = semanticKey->str();
      if (std::optional<StringRef> semanticKey =
              pairObject->getString("rhs_semantic_key"))
        pair.rhsSemanticKey = semanticKey->str();
      cache.pendingPairs.push_back(std::move(pair));
    }
  }
  return cache;
}

void OfflineEquivalenceProofResult::writeJSON(
    llvm::raw_ostream &output, llvm::StringRef universeHash,
    bool enumerationComplete, bool fingerprintComplete) const {
  // Production proof forests may retain hundreds of thousands of replayable
  // edges. Stream entries directly so report emission does not duplicate the
  // complete forest in a json::Array and a second serialized string.
  llvm::json::OStream json(output, /*IndentSize=*/2);
  json.object([&] {
    json.attribute("universe_hash", universeHash);
    json.attribute("enumeration_complete", enumerationComplete);
    json.attribute("fingerprint_complete", fingerprintComplete);
    json.attribute("proof_complete", isComplete());
    json.attribute("interrupted", interrupted);
    json.attribute("prefilter_refuted_pair_count",
                   static_cast<int64_t>(prefilterRefutedPairs));
    json.attribute("proof_candidate_pair_count",
                   static_cast<int64_t>(candidatePairs));
    json.attribute("processed_pair_count",
                   static_cast<int64_t>(processedPairs));
    json.attribute("retained_pair_count", static_cast<int64_t>(pairs.size()));
    json.attribute("proved_pair_count", static_cast<int64_t>(provedPairs));
    json.attribute("transitively_proved_pair_count",
                   static_cast<int64_t>(transitivelyProvedPairs));
    json.attribute("refuted_pair_count", static_cast<int64_t>(refutedPairs));
    json.attribute("counterexample_refuted_pair_count",
                   static_cast<int64_t>(counterexampleRefutedPairs));
    json.attribute("counterexample_model_evaluations",
                   static_cast<int64_t>(counterexampleModelEvaluations));
    json.attribute(
        "counterexample_model_evaluations_avoided",
        static_cast<int64_t>(counterexampleModelEvaluationsAvoided));
    json.attribute("symbolic_premerge_comparisons",
                   static_cast<int64_t>(symbolicPremergeComparisons));
    json.attribute("symbolic_premerge_merged_groups",
                   static_cast<int64_t>(symbolicPremergeMergedGroups));
    json.attribute("exact_post_refinement_comparisons",
                   static_cast<int64_t>(exactPostRefinementComparisons));
    json.attribute("exact_post_refinement_proved",
                   static_cast<int64_t>(exactPostRefinementProved));
    json.attribute("key_consolidation_raw_slots",
                   static_cast<int64_t>(keyConsolidationRawSlots));
    json.attribute("key_consolidation_slots",
                   static_cast<int64_t>(keyConsolidationSlots));
    json.attribute("key_consolidation_expanded",
                   static_cast<int64_t>(keyConsolidationExpanded));
    json.attribute("resolved_proof_cache_hits",
                   static_cast<int64_t>(resolvedProofCacheHits));
    json.attribute("resolved_proof_cache_rejected",
                   static_cast<int64_t>(resolvedProofCacheRejected));
    json.attribute("pending_proof_cache_attempts",
                   static_cast<int64_t>(pendingProofCacheAttempts));
    json.attribute("pending_proof_cache_resolved",
                   static_cast<int64_t>(pendingProofCacheResolved));
    json.attribute("pending_proof_cache_remaining",
                   static_cast<int64_t>(pendingProofCacheRemaining));
    json.attribute("pending_proof_cache_rejected",
                   static_cast<int64_t>(pendingProofCacheRejected));
    json.attribute("unknown_pair_count", static_cast<int64_t>(unknownPairs));
    json.attribute("oracle_comparison_count",
                   static_cast<int64_t>(oracleComparisons));
    json.attribute("used_semantic_quotient", usedSemanticQuotient);
    json.attribute("semantic_quotient_group_count",
                   static_cast<int64_t>(semanticQuotientGroups));
    json.attribute("semantic_quotient_class_count",
                   static_cast<int64_t>(semanticQuotientClasses));
    json.attribute("counterexample_jobs",
                   static_cast<int64_t>(counterexampleJobs));
    json.attributeArray("pairs", [&] {
      for (const OfflineSemanticProofPair &pair : pairs) {
        json.object([&] {
          json.attribute("lhs_graph_id", static_cast<int64_t>(pair.lhsGraphId));
          json.attribute("rhs_graph_id", static_cast<int64_t>(pair.rhsGraphId));
          json.attribute("lhs_graph_key", pair.lhsGraphKey);
          json.attribute("rhs_graph_key", pair.rhsGraphKey);
          json.attribute("status", stringifyStatus(pair.status));
          json.attribute("reason", pair.reason);
          if (!pair.getLhsSemanticKey().empty())
            json.attribute("lhs_semantic_key", pair.getLhsSemanticKey());
          if (!pair.getRhsSemanticKey().empty())
            json.attribute("rhs_semantic_key", pair.getRhsSemanticKey());
          if (!pair.proofHash.empty())
            json.attribute("proof_hash", pair.proofHash);
          if (!pair.getProofCertificate().empty())
            json.attribute("proof_certificate", pair.getProofCertificate());
        });
      }
    });
  });
  output << '\n';
}

std::string OfflineEquivalenceProofResult::toJSON(
    llvm::StringRef universeHash, bool enumerationComplete,
    bool fingerprintComplete) const {
  std::string storage;
  llvm::raw_string_ostream stream(storage);
  writeJSON(stream, universeHash, enumerationComplete, fingerprintComplete);
  return storage;
}

OfflineEquivalenceProofResult OfflineEquivalenceProver::prove(
    llvm::ArrayRef<OfflineTypedGraph> graphs,
    const OfflineSemanticFingerprintResult &fingerprints,
    const SemanticEquivalenceOracle &oracle,
    const OfflineEquivalenceProofOptions &options) const {
  OfflineEquivalenceProofResult result;
  result.counterexampleJobs = std::max(1u, options.counterexampleJobs);
  result.prefilterRefutedPairs = fingerprints.comparablePairsBefore -
                                 fingerprints.proofCandidatePairsAfter;
  auto compareDenotations = [&](const TensorDenotation &lhs,
                                const TensorDenotation &rhs) {
    return fingerprints.denotationsNormalized
               ? oracle.compareNormalized(lhs, rhs)
               : oracle.compare(lhs, rhs);
  };
  auto comparePrimaryDenotations = [&](const TensorDenotation &lhs,
                                       const TensorDenotation &rhs) {
    return fingerprints.denotationsNormalized
               ? oracle.comparePrimaryNormalized(lhs, rhs)
               : oracle.comparePrimary(lhs, rhs);
  };

  // The optional probe log records exact-probe decisions and quotient pair
  // evaluations. Compare runs by sorting on (bucket, round, pivot, member).
  std::ofstream probeLogFile;
  std::mutex probeLogMutex;
  if (const char *probeLogPath = ::getenv("TG_PROBE_LOG"))
    probeLogFile.open(probeLogPath, std::ios::app | std::ios::binary);
  auto probeLog = [&](char tag, unsigned bucketIndex, unsigned round,
                      unsigned pivotGraphId, unsigned memberGraphId,
                      int status) {
    if (!probeLogFile.is_open())
      return;
    std::lock_guard<std::mutex> lock(probeLogMutex);
    probeLogFile << tag << " bucket=" << bucketIndex << " round=" << round
                 << " pivot=" << pivotGraphId << " member=" << memberGraphId
                 << " status=" << status << "\n";
    probeLogFile.flush();
  };

  std::atomic<uint64_t> workItems{0};
  std::atomic<bool> stopInterrupted{false};
  std::mutex stopCheckMutex;
  auto shouldStop = [&]() {
    if (stopInterrupted.load(std::memory_order_relaxed))
      return true;
    if (!options.shouldStop ||
        (workItems.fetch_add(1, std::memory_order_relaxed) & 1023) != 0)
      return false;
    std::lock_guard<std::mutex> lock(stopCheckMutex);
    if (stopInterrupted.load(std::memory_order_relaxed))
      return true;
    if (!options.shouldStop())
      return false;
    stopInterrupted.store(true, std::memory_order_relaxed);
    result.interrupted = true;
    return true;
  };

  auto retainGraphKeys = [&](OfflineSemanticProofPair &pair) {
    if (!options.retainGraphKeys)
      return;
    if (pair.lhsGraphId < graphs.size())
      pair.lhsGraphKey = graphs[pair.lhsGraphId].canonicalKey;
    if (pair.rhsGraphId < graphs.size())
      pair.rhsGraphKey = graphs[pair.rhsGraphId].canonicalKey;
  };
  struct PairEvaluation {
    OfflineSemanticProofPair pair;
    bool counterexampleRefuted = false;
  };
  struct CachedCounterexampleFingerprint {
    std::atomic<bool> computed{false};
    std::optional<std::string> signature;
    std::string reason;
  };
  std::vector<CachedCounterexampleFingerprint> counterexampleFingerprints(
      fingerprints.denotations.size());
  std::mutex counterexampleFingerprintMutex;
  std::vector<std::shared_ptr<const std::string>> stableDenotationKeys(
      fingerprints.denotations.size());
  std::mutex stableDenotationKeyMutex;
  auto getStableDenotationKey =
      [&](unsigned graphId) -> const std::shared_ptr<const std::string> & {
    std::lock_guard<std::mutex> lock(stableDenotationKeyMutex);
    std::shared_ptr<const std::string> &cached = stableDenotationKeys[graphId];
    if (!cached)
      cached = std::make_shared<const std::string>(
          getStableTensorDenotationKey(*fingerprints.denotations[graphId]));
    return cached;
  };
  // Symbolic premerge is an accelerator, not a second authority. Remember its
  // primary refutations, but let its Unknown answers reach the complete oracle
  // after concrete refinement. Final negative/unknown answers are cached so
  // multiplicity accounting does not repeat a deterministic query. Proved
  // answers are intentionally replayed below to construct the persistent
  // certificate.
  llvm::DenseMap<uint64_t, SemanticProofStatus> symbolicProbeCache;
  llvm::DenseMap<uint64_t, SemanticProofResult> exactProbeCache;
  llvm::DenseSet<uint64_t> resolvedProofCacheKeys;
  llvm::DenseSet<uint64_t> loadedResolvedProofCacheKeys;
  llvm::DenseMap<uint64_t, unsigned> pendingProofCacheIndices;
  const bool retainResolvedProofCache =
      options.retainResolvedProofCache || options.resolvedProofCache ||
      options.resolvedProofCacheCheckpoint;
  result.resolvedProofCache.graphCount = graphs.size();
  if (!options.resolvedProofCacheUniverseHash.empty())
    result.resolvedProofCache.universeHash =
        options.resolvedProofCacheUniverseHash;

  // Crash-safety checkpoint cadence. The clock starts when the proof stage
  // begins, so the first snapshot lands one full interval into the run.
  std::mutex resolvedProofCacheMutex;
  auto lastResolvedProofCacheCheckpoint = std::chrono::steady_clock::now();
  auto maybeCheckpointResolvedProofCache = [&]() {
    if (!options.resolvedProofCacheCheckpoint ||
        options.resolvedProofCacheCheckpointSeconds == 0)
      return;
    const auto now = std::chrono::steady_clock::now();
    if (now - lastResolvedProofCacheCheckpoint <
        std::chrono::seconds(options.resolvedProofCacheCheckpointSeconds))
      return;
    lastResolvedProofCacheCheckpoint = now;
    options.resolvedProofCacheCheckpoint(result.resolvedProofCache);
  };

  auto retirePendingProof = [&](uint64_t key) {
    if (!pendingProofCacheIndices.erase(key))
      return;
    ++result.pendingProofCacheResolved;
    --result.pendingProofCacheRemaining;
  };

  auto rememberPendingProof = [&](unsigned lhsGraphId, unsigned rhsGraphId,
                                  StringRef reason) {
    if (!retainResolvedProofCache)
      return;
    std::lock_guard<std::mutex> lock(resolvedProofCacheMutex);
    const uint64_t key = pairKey(lhsGraphId, rhsGraphId);
    if (resolvedProofCacheKeys.contains(key))
      return;
    auto found = pendingProofCacheIndices.find(key);
    if (found != pendingProofCacheIndices.end()) {
      OfflinePendingProofPair &pending =
          result.resolvedProofCache.pendingPairs[found->second];
      ++pending.attemptCount;
      pending.lastReason = reason.str();
      return;
    }
    OfflinePendingProofPair pending;
    pending.lhsGraphId = lhsGraphId;
    pending.rhsGraphId = rhsGraphId;
    pending.lhsGraphKey = graphs[lhsGraphId].canonicalKey;
    pending.rhsGraphKey = graphs[rhsGraphId].canonicalKey;
    pending.attemptCount = 1;
    pending.lastReason = reason.str();
    pending.lhsSemanticKey = *getStableDenotationKey(lhsGraphId);
    pending.rhsSemanticKey = *getStableDenotationKey(rhsGraphId);
    pendingProofCacheIndices.try_emplace(
        key, result.resolvedProofCache.pendingPairs.size());
    result.resolvedProofCache.pendingPairs.push_back(std::move(pending));
    ++result.pendingProofCacheRemaining;
    // Unknown pairs also make forward progress worth snapshotting: a kill
    // mid-budget would otherwise re-run their full retry chain.
    maybeCheckpointResolvedProofCache();
  };

  auto rememberResolvedProof = [&](unsigned lhsGraphId, unsigned rhsGraphId,
                                   const SemanticProofResult &proof,
                                   const OfflineSemanticProofPair *evaluated =
                                       nullptr) {
    if (proof.status == SemanticProofStatus::Unknown ||
        (proof.status == SemanticProofStatus::Proved && !proof.proof))
      return;
    std::lock_guard<std::mutex> lock(resolvedProofCacheMutex);
    const uint64_t key = pairKey(lhsGraphId, rhsGraphId);
    if (!resolvedProofCacheKeys.insert(key).second)
      return;
    if (!retainResolvedProofCache)
      return;
    OfflineSemanticProofPair pair;
    pair.lhsGraphId = lhsGraphId;
    pair.rhsGraphId = rhsGraphId;
    pair.lhsGraphKey = graphs[lhsGraphId].canonicalKey;
    pair.rhsGraphKey = graphs[rhsGraphId].canonicalKey;
    pair.status = proof.status;
    if (proof.status == SemanticProofStatus::Proved) {
      if (evaluated) {
        pair.proofHash = evaluated->proofHash;
        pair.proofCertificate = evaluated->proofCertificate;
      } else {
        pair.proofHash = proof.proof->getStableHash();
        pair.proofCertificate = proof.proof->toJSON();
      }
    }
    retirePendingProof(key);
    result.resolvedProofCache.pairs.push_back(std::move(pair));
    maybeCheckpointResolvedProofCache();
  };

  if (options.resolvedProofCache) {
    for (const OfflineSemanticProofPair &cached :
         options.resolvedProofCache->pairs) {
      if (cached.status == SemanticProofStatus::Unknown ||
          cached.lhsGraphId >= graphs.size() ||
          cached.rhsGraphId >= graphs.size() ||
          graphs[cached.lhsGraphId].canonicalKey != cached.lhsGraphKey ||
          graphs[cached.rhsGraphId].canonicalKey != cached.rhsGraphKey) {
        ++result.resolvedProofCacheRejected;
        continue;
      }
      const uint64_t key = pairKey(cached.lhsGraphId, cached.rhsGraphId);
      if (!resolvedProofCacheKeys.insert(key).second)
        continue;
      if (cached.status == SemanticProofStatus::Refuted) {
        loadedResolvedProofCacheKeys.insert(key);
        symbolicProbeCache.try_emplace(key, SemanticProofStatus::Refuted);
        result.resolvedProofCache.pairs.push_back(cached);
        continue;
      }

      std::string decodeError;
      MLIRContext &context =
          *graphs[cached.lhsGraphId].resultType.getContext();
      std::optional<SemanticEquivalenceProof> decoded =
          SemanticEquivalenceProof::fromJSON(cached.getProofCertificate(),
                                             context, decodeError);
      if (!decoded || decoded->getStableHash() != cached.proofHash) {
        resolvedProofCacheKeys.erase(key);
        ++result.resolvedProofCacheRejected;
        continue;
      }
      SemanticProofResult proof;
      proof.status = SemanticProofStatus::Proved;
      proof.reason = "reused resolved proof cache certificate";
      proof.proof = std::move(*decoded);
      loadedResolvedProofCacheKeys.insert(key);
      exactProbeCache.try_emplace(key, std::move(proof));
      result.resolvedProofCache.pairs.push_back(cached);
    }
    for (const OfflinePendingProofPair &cached :
         options.resolvedProofCache->pendingPairs) {
      const uint64_t key = pairKey(cached.lhsGraphId, cached.rhsGraphId);
      if (cached.lhsGraphId >= graphs.size() ||
          cached.rhsGraphId >= graphs.size() ||
          cached.lhsGraphId >= fingerprints.denotations.size() ||
          cached.rhsGraphId >= fingerprints.denotations.size() ||
          !fingerprints.denotations[cached.lhsGraphId] ||
          !fingerprints.denotations[cached.rhsGraphId] ||
          graphs[cached.lhsGraphId].canonicalKey != cached.lhsGraphKey ||
          graphs[cached.rhsGraphId].canonicalKey != cached.rhsGraphKey ||
          resolvedProofCacheKeys.contains(key) ||
          pendingProofCacheIndices.contains(key)) {
        ++result.pendingProofCacheRejected;
        continue;
      }
      pendingProofCacheIndices.try_emplace(
          key, result.resolvedProofCache.pendingPairs.size());
      result.resolvedProofCache.pendingPairs.push_back(cached);
      OfflinePendingProofPair &pending =
          result.resolvedProofCache.pendingPairs.back();
      if (pending.lhsSemanticKey.empty())
        pending.lhsSemanticKey = *getStableDenotationKey(pending.lhsGraphId);
      if (pending.rhsSemanticKey.empty())
        pending.rhsSemanticKey = *getStableDenotationKey(pending.rhsGraphId);
      ++result.pendingProofCacheRemaining;
    }
  }

  // Retry the persisted Unknown frontier before searching for new pairs. The
  // entries are only scheduling hints: every one is submitted to the current
  // exact oracle again, and only a fresh Proved/Refuted result becomes cached
  // evidence. Batching preserves cooperative wall/RSS cancellation.
  if (!pendingProofCacheIndices.empty()) {
    SmallVector<std::pair<uint64_t, unsigned>, 0> frontier;
    frontier.reserve(pendingProofCacheIndices.size());
    for (const auto &entry : pendingProofCacheIndices)
      frontier.push_back({entry.first, entry.second});
    llvm::sort(frontier, [](const auto &lhs, const auto &rhs) {
      return lhs.first < rhs.first;
    });
    constexpr unsigned kPendingProofBatchSize = 8192;
    for (unsigned begin = 0; begin < frontier.size();
         begin += kPendingProofBatchSize) {
      const unsigned count = std::min<unsigned>(
          kPendingProofBatchSize, frontier.size() - begin);
      std::vector<SemanticProofResult> outcomes(count);
      parallelForWork(count, result.counterexampleJobs,
                      [&](unsigned localIndex) {
                        const OfflinePendingProofPair &pending =
                            result.resolvedProofCache.pendingPairs[
                                frontier[begin + localIndex].second];
                        outcomes[localIndex] = compareDenotations(
                            *fingerprints.denotations[pending.lhsGraphId],
                            *fingerprints.denotations[pending.rhsGraphId]);
                      });
      result.oracleComparisons += count;
      result.pendingProofCacheAttempts += count;
      for (unsigned localIndex = 0; localIndex < count; ++localIndex) {
        const uint64_t key = frontier[begin + localIndex].first;
        const unsigned pendingIndex = frontier[begin + localIndex].second;
        OfflinePendingProofPair &pending =
            result.resolvedProofCache.pendingPairs[pendingIndex];
        SemanticProofResult &outcome = outcomes[localIndex];
        if (outcome.status == SemanticProofStatus::Unknown) {
          ++pending.attemptCount;
          pending.lastReason = outcome.reason;
          continue;
        }
        const unsigned lhsGraphId = pending.lhsGraphId;
        const unsigned rhsGraphId = pending.rhsGraphId;
        rememberResolvedProof(lhsGraphId, rhsGraphId, outcome);
        if (outcome.status == SemanticProofStatus::Proved && outcome.proof)
          exactProbeCache.try_emplace(key, std::move(outcome));
        else if (outcome.status == SemanticProofStatus::Refuted)
          symbolicProbeCache.try_emplace(key, SemanticProofStatus::Refuted);
      }
      if (options.shouldStop && options.shouldStop()) {
        result.interrupted = true;
        return result;
      }
      // Long batches of pending-frontier replays can run without any new
      // pending/resolved insertions; checkpoint on the batch boundary too.
      maybeCheckpointResolvedProofCache();
    }
  }
  auto getCounterexampleFingerprint =
      [&](unsigned graphId) -> const CachedCounterexampleFingerprint & {
    CachedCounterexampleFingerprint &cached =
        counterexampleFingerprints[graphId];
    if (cached.computed.load(std::memory_order_acquire))
      return cached;
    std::lock_guard<std::mutex> lock(counterexampleFingerprintMutex);
    if (!cached.computed.load(std::memory_order_relaxed)) {
      cached.signature =
          OfflineSemanticFingerprinter::fingerprintDenotationRange(
              *fingerprints.denotations[graphId], fingerprints.modelCount,
              options.additionalCounterexampleModels, cached.reason);
      result.counterexampleModelEvaluations +=
          options.additionalCounterexampleModels;
      cached.computed.store(true, std::memory_order_release);
    }
    return cached;
  };
  // G12: tri-state outcome of one pair comparison plus the serial path that
  // produced it. Workers compute these concurrently during parallel closure
  // evaluation; every cache write stays on the replaying thread so cache
  // contents and emission order match the serial schedule exactly.
  enum class PairOutcomeKind {
    DenotationUnavailable,
    CounterexampleRefuted,
    ExactCacheHit,
    SymbolicCacheHit,
    FreshCompare,
  };
  struct PairOutcome {
    PairOutcomeKind kind = PairOutcomeKind::FreshCompare;
    SemanticProofResult proof;
  };

  // Pure, read-only outcome computation for one pair. Mirrors the outcome
  // path of the serial evaluatePair (denotation guards, counterexample
  // filter, probe-cache reads, oracle call). The counterexample memo publishes
  // computed fingerprints once, so parallel readers can reuse them directly.
  auto computePairOutcome =
      [&](unsigned lhsGraphId, unsigned rhsGraphId,
          llvm::DenseMap<uint64_t, SemanticProofStatus> *localSymbolicCache =
              nullptr) -> PairOutcome {
    PairOutcome outcome;
    if (lhsGraphId >= fingerprints.denotations.size() ||
        rhsGraphId >= fingerprints.denotations.size() ||
        !fingerprints.denotations[lhsGraphId] ||
        !fingerprints.denotations[rhsGraphId]) {
      outcome.kind = PairOutcomeKind::DenotationUnavailable;
      outcome.proof.status = SemanticProofStatus::Unknown;
      outcome.proof.reason = "denotation unavailable after fingerprinting";
      return outcome;
    }
    bool sameExactDenotation =
        lhsGraphId < fingerprints.exactDenotationGroupIds.size() &&
        rhsGraphId < fingerprints.exactDenotationGroupIds.size() &&
        fingerprints.exactDenotationGroupIds[lhsGraphId] ==
            fingerprints.exactDenotationGroupIds[rhsGraphId];
    if (!sameExactDenotation &&
        options.additionalCounterexampleModels != 0) {
      const CachedCounterexampleFingerprint &lhsFingerprint =
          getCounterexampleFingerprint(lhsGraphId);
      const CachedCounterexampleFingerprint &rhsFingerprint =
          getCounterexampleFingerprint(rhsGraphId);
      if (lhsFingerprint.signature && rhsFingerprint.signature &&
          *lhsFingerprint.signature != *rhsFingerprint.signature) {
        outcome.kind = PairOutcomeKind::CounterexampleRefuted;
        outcome.proof.status = SemanticProofStatus::Refuted;
        outcome.proof.reason =
            (llvm::Twine(
                 "concrete semantic counterexample in model range [") +
             llvm::Twine(fingerprints.modelCount) + ", " +
             llvm::Twine(fingerprints.modelCount +
                         options.additionalCounterexampleModels) +
             ")")
                .str();
        return outcome;
      }
    }
    const uint64_t key = pairKey(lhsGraphId, rhsGraphId);
    auto cachedExact = exactProbeCache.find(key);
    if (cachedExact != exactProbeCache.end()) {
      outcome.kind = PairOutcomeKind::ExactCacheHit;
      outcome.proof = cachedExact->second;
      return outcome;
    }
    if (localSymbolicCache) {
      auto cachedLocal = localSymbolicCache->find(key);
      if (cachedLocal != localSymbolicCache->end() &&
          cachedLocal->second != SemanticProofStatus::Proved) {
        outcome.kind = PairOutcomeKind::SymbolicCacheHit;
        outcome.proof.status = cachedLocal->second;
        outcome.proof.reason =
            outcome.proof.status == SemanticProofStatus::Refuted
                ? "reused symbolic premerge refutation"
                : "reused symbolic premerge unknown result";
        return outcome;
      }
    }
    auto cachedProbe = symbolicProbeCache.find(key);
    if (cachedProbe != symbolicProbeCache.end() &&
        cachedProbe->second != SemanticProofStatus::Proved) {
      outcome.kind = PairOutcomeKind::SymbolicCacheHit;
      outcome.proof.status = cachedProbe->second;
      outcome.proof.reason =
          outcome.proof.status == SemanticProofStatus::Refuted
              ? "reused symbolic premerge refutation"
              : "reused symbolic premerge unknown result";
      return outcome;
    }
    outcome.kind = PairOutcomeKind::FreshCompare;
    outcome.proof = compareDenotations(
        *fingerprints.denotations[lhsGraphId],
        *fingerprints.denotations[rhsGraphId]);
    return outcome;
  };

  // Serial bookkeeping for one pair outcome: status/certificate assembly,
  // replay verification, and cache writes in exactly the order and under
  // exactly the conditions the original inline evaluatePair used.
  std::mutex symbolicProbeCacheMutex;
  std::mutex mlirContextMutex;
  auto finishPairEvaluation =
      [&](unsigned lhsGraphId, unsigned rhsGraphId, const PairOutcome &outcome,
          bool replaySerializedCertificate = true,
          llvm::DenseMap<uint64_t, SemanticProofStatus> *localSymbolicCache =
              nullptr,
          uint64_t *localOracleComparisons = nullptr,
          const SemanticEquivalenceOracle *certificateOracle = nullptr)
      -> PairEvaluation {
    PairEvaluation evaluation;
    OfflineSemanticProofPair &pair = evaluation.pair;
    pair.lhsGraphId = lhsGraphId;
    pair.rhsGraphId = rhsGraphId;
    switch (outcome.kind) {
    case PairOutcomeKind::DenotationUnavailable:
      pair.status = SemanticProofStatus::Unknown;
      pair.reason = outcome.proof.reason;
      probeLog('Q', 0, 0, lhsGraphId, rhsGraphId,
               static_cast<int>(pair.status));
      return evaluation;
    case PairOutcomeKind::CounterexampleRefuted:
      pair.status = SemanticProofStatus::Refuted;
      pair.reason = outcome.proof.reason;
      evaluation.counterexampleRefuted = true;
      probeLog('Q', 0, 0, lhsGraphId, rhsGraphId,
               static_cast<int>(pair.status));
      return evaluation;
    case PairOutcomeKind::SymbolicCacheHit:
      pair.status = outcome.proof.status;
      pair.reason = outcome.proof.reason;
      if (pair.status == SemanticProofStatus::Unknown) {
        pair.sharedLhsSemanticKey = getStableDenotationKey(lhsGraphId);
        pair.sharedRhsSemanticKey = getStableDenotationKey(rhsGraphId);
      }
      probeLog('Q', 0, 0, lhsGraphId, rhsGraphId,
               static_cast<int>(pair.status));
      return evaluation;
    case PairOutcomeKind::ExactCacheHit:
    case PairOutcomeKind::FreshCompare:
      break;
    }
    const bool freshOutcome = outcome.kind == PairOutcomeKind::FreshCompare;
    if (freshOutcome) {
      if (localOracleComparisons)
        ++(*localOracleComparisons);
      else
        ++result.oracleComparisons;
    }
    const SemanticProofResult &proof = outcome.proof;
    pair.status = proof.status;
    pair.reason = proof.reason;
    // Remember deterministic negative/unknown answers so multiplicity
    // accounting can reuse them. A proved exact-probe result already carries
    // its certificate and reaches the serialization/replay path below without
    // invoking the backend a second time.
    if (pair.status != SemanticProofStatus::Proved) {
      const uint64_t key = pairKey(pair.lhsGraphId, pair.rhsGraphId);
      if (localSymbolicCache)
        localSymbolicCache->insert_or_assign(key, pair.status);
      else {
        std::lock_guard<std::mutex> lock(symbolicProbeCacheMutex);
        symbolicProbeCache.insert_or_assign(key, pair.status);
      }
    }
    if (pair.status == SemanticProofStatus::Proved && proof.proof) {
      pair.proofHash = proof.proof->getStableHash();
      pair.proofCertificate = proof.proof->toJSON();
      if (replaySerializedCertificate) {
        std::string decodeError;
        std::optional<SemanticEquivalenceProof> decoded;
        {
          std::lock_guard<std::mutex> lock(mlirContextMutex);
          MLIRContext &context =
              *graphs[pair.lhsGraphId].resultType.getContext();
          decoded = SemanticEquivalenceProof::fromJSON(pair.proofCertificate,
                                                       context, decodeError);
        }
        const SemanticEquivalenceOracle &replayOracle =
            certificateOracle ? *certificateOracle : oracle;
        SemanticProofResult replay = decoded ? replayOracle.replay(*decoded)
                                             : SemanticProofResult{};
        if (!replay.isProved() || !replay.proof ||
            replay.proof->getStableHash() != pair.proofHash) {
          pair.status = SemanticProofStatus::Unknown;
          pair.proofHash.clear();
          pair.proofCertificate.clear();
          if (!decodeError.empty())
            pair.reason = "proof certificate decode failed: " + decodeError;
          else if (!replay.isProved() || !replay.proof)
            pair.reason = "deserialized proof replay failed: " + replay.reason;
          else {
            pair.reason = "deserialized proof replay hash mismatch";
            if (FILE *replayDebug = fopen("/tmp/r2replay_debug.jsonl", "a")) {
              std::string replayOrigJson = proof.proof->toJSON();
              std::string replayDecodedJson = decoded->toJSON();
              std::string replayedJson = replay.proof->toJSON();
              fprintf(replayDebug,
                      "{\"orig\":%s,\"decoded\":%s,\"replayed\":%s}\n",
                      replayOrigJson.c_str(), replayDecodedJson.c_str(),
                      replayedJson.c_str());
              fclose(replayDebug);
            }
          }
        }
      }
    }
    if (pair.status == SemanticProofStatus::Unknown) {
      pair.sharedLhsSemanticKey = getStableDenotationKey(pair.lhsGraphId);
      pair.sharedRhsSemanticKey = getStableDenotationKey(pair.rhsGraphId);
      if (freshOutcome)
        rememberPendingProof(pair.lhsGraphId, pair.rhsGraphId, pair.reason);
    } else if (freshOutcome) {
      rememberResolvedProof(pair.lhsGraphId, pair.rhsGraphId, proof, &pair);
    }
    probeLog('Q', 0, 0, pair.lhsGraphId, pair.rhsGraphId,
             static_cast<int>(pair.status));
    return evaluation;
  };

  auto evaluatePair =
      [&](unsigned lhsGraphId, unsigned rhsGraphId,
          bool replaySerializedCertificate = true,
          llvm::DenseMap<uint64_t, SemanticProofStatus> *localSymbolicCache =
              nullptr,
          uint64_t *localOracleComparisons = nullptr) -> PairEvaluation {
    return finishPairEvaluation(
        lhsGraphId, rhsGraphId,
        computePairOutcome(lhsGraphId, rhsGraphId, localSymbolicCache),
        replaySerializedCertificate, localSymbolicCache,
        localOracleComparisons);
  };

  auto retryUnknownPair =
      [&](PairEvaluation evaluation,
          llvm::DenseMap<uint64_t, SemanticProofStatus> *localSymbolicCache,
          uint64_t *localOracleComparisons) -> PairEvaluation {
    const auto *retryOracle = options.residualProofOracle;
    if (!retryOracle || evaluation.pair.status != SemanticProofStatus::Unknown)
      return evaluation;
    const unsigned lhs = evaluation.pair.lhsGraphId;
    const unsigned rhs = evaluation.pair.rhsGraphId;
    if (lhs >= fingerprints.denotations.size() ||
        rhs >= fingerprints.denotations.size() ||
        !fingerprints.denotations[lhs] || !fingerprints.denotations[rhs])
      return evaluation;

    PairOutcome retry;
    auto exact = exactProbeCache.find(pairKey(lhs, rhs));
    if (exact != exactProbeCache.end() && exact->second.isProved()) {
      retry.kind = PairOutcomeKind::ExactCacheHit;
      retry.proof = exact->second;
    } else {
      const TensorDenotation &lhsDenotation = *fingerprints.denotations[lhs];
      const TensorDenotation &rhsDenotation = *fingerprints.denotations[rhs];
      retry.proof = fingerprints.denotationsNormalized
                        ? retryOracle->compareNormalized(lhsDenotation,
                                                         rhsDenotation)
                        : retryOracle->compare(lhsDenotation, rhsDenotation);
    }
    return finishPairEvaluation(lhs, rhs, retry,
                                /*replaySerializedCertificate=*/true,
                                localSymbolicCache, localOracleComparisons,
                                retryOracle);
  };

  // Production output keeps a replayable proof forest and omits individual
  // refuted pairs. In that mode, quotient each fingerprint bucket by the exact
  // normalized denotation before invoking the oracle. This is generic over the
  // semantic language: equal stable denotation keys are still connected by
  // replayed proof certificates, while different keys are compared through
  // one representative of each discovered equivalence class. Logical pair
  // counts remain exact without materializing an O(N^2) pair set.
  bool canUseSemanticQuotient =
      options.pruneTransitivelyImpliedPairs && !options.retainRefutedPairs &&
      fingerprints.wildcardGraphIds.empty();
  if (canUseSemanticQuotient)
    for (const OfflineSemanticFingerprintBucket &bucket : fingerprints.buckets)
      for (unsigned graphId : bucket.graphIds)
        if (graphId >= fingerprints.denotations.size() ||
            !fingerprints.denotations[graphId]) {
          canUseSemanticQuotient = false;
          break;
        }

  if (canUseSemanticQuotient &&
      options.additionalCounterexampleModels != 0) {
    bool hasGlobalExactGroupIds =
        fingerprints.exactDenotationGroupIds.size() ==
        fingerprints.denotations.size();
    if (hasGlobalExactGroupIds)
      for (const OfflineSemanticFingerprintBucket &bucket :
           fingerprints.buckets) {
        if (bucket.graphIds.size() < 2)
          continue;
        for (unsigned graphId : bucket.graphIds)
          if (fingerprints.exactDenotationGroupIds[graphId] ==
              std::numeric_limits<unsigned>::max()) {
            hasGlobalExactGroupIds = false;
            break;
          }
        if (!hasGlobalExactGroupIds)
          break;
      }

    struct AdaptiveCounterexampleBucket {
      std::string familyFingerprint;
      std::string signature;
      SmallVector<unsigned, 8> representatives;
    };
    SmallVector<AdaptiveCounterexampleBucket, 64> active;
    llvm::DenseMap<unsigned, SmallVector<unsigned, 4>> premergedMembers;
    struct PremergedClass {
      unsigned representative = 0;
      SmallVector<unsigned, 4> members;
    };
    struct BucketPremergeWork {
      std::string fingerprint;
      SmallVector<unsigned, 0> remaining;
      SmallVector<PremergedClass, 8> classes;
      bool hasUnknownRelation = false;
    };
    SmallVector<BucketPremergeWork, 64> premergeWork;
    for (const OfflineSemanticFingerprintBucket &bucket :
         fingerprints.buckets) {
      if (bucket.graphIds.size() < 2)
        continue;

      llvm::DenseSet<unsigned> seen;
      SmallVector<unsigned, 0> exactRepresentatives;
      for (unsigned graphId : bucket.graphIds) {
        unsigned identity = hasGlobalExactGroupIds
                                ? fingerprints.exactDenotationGroupIds[graphId]
                                : graphId;
        if (seen.insert(identity).second)
          exactRepresentatives.push_back(graphId);
      }

      // One exact denotation group needs no negative filter: every member is
      // connected by an exact-normal-form certificate below. For a real
      // collision, refine only the sub-buckets that still contain two or more
      // distinct exact groups. This is the same generic adaptive partition as
      // the primary fingerprinter, continued over the extra model range.
      if (exactRepresentatives.size() < 2) {
        if (!exactRepresentatives.empty()) {
          CachedCounterexampleFingerprint &cached =
              counterexampleFingerprints[exactRepresentatives.front()];
          cached.signature = bucket.fingerprint + ":only";
          cached.computed = true;
        }
        continue;
      }

      premergeWork.push_back(
          {bucket.fingerprint, std::move(exactRepresentatives), {}, false});
    }

    // Concrete models are poor at separating expressions that the cheap
    // normalizer can already prove equal. Before spending up to 96 more
    // evaluations on each exact normal form, probe at most eight class pivots
    // per bucket with that primary procedure only. Expensive exact backends
    // (for example Z3) are deliberately deferred until after concrete
    // fingerprint refinement; invoking them here makes millions of candidates
    // consume their timeout before the cheap counterexample filter can split
    // the bucket. Final e-class construction below still proves every retained
    // relation with the complete oracle and replays its serialized certificate.
    constexpr unsigned kPremergeClassProbeLimit = 8;
    struct SymbolicProbe {
      unsigned bucketIndex = 0;
      unsigned graphId = 0;
      unsigned pivotGraphId = 0;
    };
    for (unsigned round = 0; round < kPremergeClassProbeLimit; ++round) {
      SmallVector<SymbolicProbe, 0> probes;
      std::vector<unsigned> newClassIndices(
          premergeWork.size(), std::numeric_limits<unsigned>::max());
      for (auto [bucketIndex, work] : llvm::enumerate(premergeWork)) {
        if (work.remaining.empty())
          continue;
        const unsigned pivot = work.remaining.front();
        newClassIndices[bucketIndex] = work.classes.size();
        work.classes.push_back({pivot, {pivot}});
        for (unsigned index = 1; index < work.remaining.size(); ++index)
          probes.push_back({static_cast<unsigned>(bucketIndex),
                            work.remaining[index], pivot});
      }
      if (probes.empty()) {
        for (BucketPremergeWork &work : premergeWork)
          work.remaining.clear();
        break;
      }

      std::vector<SemanticProofStatus> statuses(
          probes.size(), SemanticProofStatus::Unknown);
      parallelForWork(probes.size(), result.counterexampleJobs,
                      [&](unsigned index) {
                        const SymbolicProbe &probe = probes[index];
                        const TensorDenotation &lhs =
                            *fingerprints.denotations[probe.graphId];
                        const TensorDenotation &rhs =
                            *fingerprints.denotations[probe.pivotGraphId];
                        statuses[index] =
                            comparePrimaryDenotations(lhs, rhs).status;
                      });
      result.symbolicPremergeComparisons += probes.size();

      std::vector<SmallVector<unsigned, 0>> survivors(premergeWork.size());
      for (auto [index, probe] : llvm::enumerate(probes)) {
        if (statuses[index] == SemanticProofStatus::Proved) {
          premergeWork[probe.bucketIndex]
              .classes[newClassIndices[probe.bucketIndex]]
              .members.push_back(probe.graphId);
          ++result.symbolicPremergeMergedGroups;
        } else {
          // A primary refutation is final. A primary Unknown is not cached:
          // the complete oracle must get a chance to ask its exact fallback
          // after concrete refinement has reduced the search space.
          if (statuses[index] == SemanticProofStatus::Refuted)
            symbolicProbeCache.try_emplace(
                pairKey(probe.graphId, probe.pivotGraphId), statuses[index]);
          survivors[probe.bucketIndex].push_back(probe.graphId);
          if (statuses[index] == SemanticProofStatus::Unknown)
            premergeWork[probe.bucketIndex].hasUnknownRelation = true;
        }
      }
      for (auto [bucketIndex, work] : llvm::enumerate(premergeWork))
        work.remaining = std::move(survivors[bucketIndex]);
      if (options.shouldStop && options.shouldStop()) {
        result.interrupted = true;
        return result;
      }
    }

    // More than eight pairwise-distinct classes are left as independent
    // representatives. The concrete partition can still refute them; no
    // equality is inferred from reaching the symbolic search budget.
    uint64_t eagerModelEvaluations = 0;
    for (BucketPremergeWork &work : premergeWork) {
      if (work.remaining.size() > 1)
        work.hasUnknownRelation = true;
      for (unsigned graphId : work.remaining)
        work.classes.push_back({graphId, {graphId}});

      SmallVector<unsigned, 0> representatives;
      representatives.reserve(work.classes.size());
      for (PremergedClass &premerged : work.classes) {
        representatives.push_back(premerged.representative);
        premergedMembers.try_emplace(premerged.representative,
                                     std::move(premerged.members));
      }
      if (representatives.size() < 2) {
        for (unsigned graphId :
             premergedMembers.find(representatives.front())->second) {
          CachedCounterexampleFingerprint &cached =
              counterexampleFingerprints[graphId];
          cached.signature = work.fingerprint + ":symbolic-only";
          cached.computed = true;
        }
        continue;
      }
      if (!work.hasUnknownRelation) {
        // Every cross-class relation in this bucket was symbolically refuted.
        // Mark the cache as computed-without-a-concrete-signature so the final
        // classification repeats the exact oracle comparisons instead of
        // spending concrete models or misreporting a symbolic refutation as a
        // sampled counterexample.
        for (unsigned representative : representatives)
          for (unsigned graphId :
               premergedMembers.find(representative)->second)
            counterexampleFingerprints[graphId].computed = true;
        continue;
      }
      eagerModelEvaluations +=
          static_cast<uint64_t>(representatives.size()) *
          options.additionalCounterexampleModels;
      active.push_back({work.fingerprint, work.fingerprint + ":0",
                        std::move(representatives)});
    }

    auto completeBucket = [&](AdaptiveCounterexampleBucket &completed) {
      for (unsigned graphId : completed.representatives) {
        auto members = premergedMembers.find(graphId);
        if (members == premergedMembers.end()) {
          CachedCounterexampleFingerprint &cached =
              counterexampleFingerprints[graphId];
          cached.signature = completed.signature;
          cached.computed = true;
          continue;
        }
        for (unsigned member : members->second) {
          CachedCounterexampleFingerprint &cached =
              counterexampleFingerprints[member];
          cached.signature = completed.signature;
          cached.computed = true;
        }
      }
    };

    // Continue every primary collision bucket together. One flattened batch
    // per model keeps all requested workers busy even after refinement has
    // produced many two- or three-member buckets, and it avoids creating a
    // fresh thread team for every small bucket.
    uint64_t nextPartitionId = 0;
    for (unsigned modelOffset = 0;
         modelOffset < options.additionalCounterexampleModels &&
         !active.empty();
         ++modelOffset) {
      SmallVector<AdaptiveCounterexampleBucket, 64> next;
      SmallVector<unsigned, 0> evaluationGraphIds;
      SmallVector<unsigned, 0> evaluationOffsets;
      evaluationOffsets.reserve(active.size() + 1);
      evaluationOffsets.push_back(0);
      for (AdaptiveCounterexampleBucket &collision : active) {
        if (collision.representatives.size() == 1) {
          completeBucket(collision);
          evaluationOffsets.push_back(evaluationGraphIds.size());
          continue;
        }
        evaluationGraphIds.append(collision.representatives.begin(),
                                  collision.representatives.end());
        evaluationOffsets.push_back(evaluationGraphIds.size());
      }

      struct ModelEvaluation {
        std::optional<std::string> fingerprint;
        std::string reason;
      };
      std::vector<ModelEvaluation> evaluations(evaluationGraphIds.size());
      parallelForWork(
          evaluationGraphIds.size(), result.counterexampleJobs,
          [&](unsigned index) {
            const unsigned graphId = evaluationGraphIds[index];
            evaluations[index].fingerprint =
                OfflineSemanticFingerprinter::fingerprintDenotationRange(
                    *fingerprints.denotations[graphId],
                    fingerprints.modelCount + modelOffset,
                    /*modelCount=*/1, evaluations[index].reason);
          });
      result.counterexampleModelEvaluations += evaluationGraphIds.size();

      for (auto [collisionIndex, collision] : llvm::enumerate(active)) {
        const unsigned begin = evaluationOffsets[collisionIndex];
        const unsigned end = evaluationOffsets[collisionIndex + 1];
        if (begin == end)
          continue;
        llvm::StringMap<SmallVector<unsigned, 8>> partitions;
        for (unsigned index = begin; index < end; ++index) {
          const unsigned graphId = evaluationGraphIds[index];
          ModelEvaluation &evaluation = evaluations[index];
          if (!evaluation.fingerprint) {
            auto members = premergedMembers.find(graphId);
            if (members == premergedMembers.end()) {
              CachedCounterexampleFingerprint &cached =
                  counterexampleFingerprints[graphId];
              cached.reason = evaluation.reason;
              cached.computed = true;
            } else {
              for (unsigned member : members->second) {
                CachedCounterexampleFingerprint &cached =
                    counterexampleFingerprints[member];
                cached.reason = evaluation.reason;
                cached.computed = true;
              }
            }
            continue;
          }
          partitions[*evaluation.fingerprint].push_back(graphId);
        }
        for (auto &partition : partitions) {
          AdaptiveCounterexampleBucket child;
          child.familyFingerprint = collision.familyFingerprint;
          // The label is an opaque partition identity, not a proof hash. A
          // bounded stable label avoids retaining a model-history string whose
          // length grows with every refinement round.
          child.signature =
              (llvm::Twine(child.familyFingerprint) + ":" +
               llvm::Twine(++nextPartitionId))
                  .str();
          child.representatives = std::move(partition.second);
          next.push_back(std::move(child));
        }
      }
      active = std::move(next);
      if (options.shouldStop && options.shouldStop()) {
        result.interrupted = true;
        return result;
      }
    }
    // Concrete signatures have now removed cheap counterexamples. Probe the
    // remaining relations with an optional exact backend in parallel, cache
    // every answer, and let final proof-forest construction consume those
    // answers without serializing millions of SMT calls. Bounded batches keep
    // the wall/RSS gate responsive even when one signature bucket is large.
    if (oracle.hasFallbackBackend() && !active.empty()) {
      struct ExactProbe {
        unsigned bucketIndex = 0;
        unsigned graphId = 0;
        unsigned pivotGraphId = 0;
        // Key-level consolidation: every graph id sharing the representative's
        // stable denotation key in this bucket round. Empty when consolidation
        // is disabled, in which case graphId is the sole member.
        SmallVector<unsigned, 1> members;
      };
      std::vector<SmallVector<unsigned, 0>> remaining(active.size());
      for (auto [bucketIndex, collision] : llvm::enumerate(active))
        remaining[bucketIndex].append(collision.representatives.begin(),
                                      collision.representatives.end());

      constexpr unsigned kExactProbeClassLimit = 8;
      constexpr unsigned kExactProbeBatchSize = 8192;
      if (options.pipelinedExactProbe) {
        // Per-bucket round pipelines (G11). Each bucket advances its own
        // exact-probe rounds independently: probes are dispatched to a
        // persistent worker pool and completions are applied as they arrive,
        // so a thin tail of hard z3 queries no longer serializes the worker
        // fleet once buckets shrink. Determinism: surviving members are
        // rebuilt in the original remaining order at every round advance, and
        // probe answers are pure functions of (lhs, rhs), so the proof
        // relation and emitted certificates match the barrier schedule; only
        // the completion order of the bookkeeping differs.
        struct BucketPipeline {
          SmallVector<unsigned, 0> remaining;
          SmallVector<ExactProbe, 0> roundProbes;
          // G11: snapshot of `remaining` when the round was generated, used to
          // rebuild `remaining` in the original order regardless of probe
          // completion order.
          SmallVector<unsigned, 0> roundMembers;
          // G11: members that survived this round, in completion order. The
          // rebuild above restores the canonical order.
          SmallVector<unsigned, 0> roundSurvivors;
          size_t consumed = 0;
          // G11: probes of this round dispatched to the pool and not yet
          // applied. Cache hits complete synchronously and never count.
          uint64_t outstanding = 0;
          bool roundDispatched = false;
          bool finished = false;
          unsigned round = 0;
        };
        std::vector<BucketPipeline> pipelines(active.size());
        auto generateRound = [&](BucketPipeline &pipe, unsigned bucketIndex) {
          pipe.roundProbes.clear();
          pipe.consumed = 0;
          pipe.roundSurvivors.clear();
          pipe.roundMembers.clear();
          pipe.roundDispatched = false;
          pipe.outstanding = 0;
          if (pipe.remaining.size() < 2 ||
              pipe.round >= kExactProbeClassLimit)
            return;
          pipe.roundMembers.append(pipe.remaining.begin(),
                                   pipe.remaining.end());
          const unsigned pivot = pipe.remaining.front();
          llvm::StringMap<unsigned> keySlots;
          for (unsigned index = 1; index < pipe.remaining.size(); ++index) {
            const unsigned member = pipe.remaining[index];
            if (options.keyLevelProofMemo) {
              StringRef memberKey = *getStableDenotationKey(member);
              auto found = keySlots.find(memberKey);
              if (found != keySlots.end()) {
                pipe.roundProbes[found->second].members.push_back(member);
                continue;
              }
            }
            pipe.roundProbes.push_back(
                {bucketIndex, member, pivot, {}});
            if (options.keyLevelProofMemo) {
              pipe.roundProbes.back().members.push_back(member);
              keySlots[*getStableDenotationKey(member)] =
                  pipe.roundProbes.size() - 1;
            }
          }
          if (options.keyLevelProofMemo) {
            result.keyConsolidationRawSlots +=
                pipe.remaining.size() - 1;
            result.keyConsolidationSlots += pipe.roundProbes.size();
          }
        };
        for (unsigned bucketIndex = 0; bucketIndex < active.size();
             ++bucketIndex) {
          pipelines[bucketIndex].remaining.append(
              active[bucketIndex].representatives.begin(),
              active[bucketIndex].representatives.end());
          generateRound(pipelines[bucketIndex], bucketIndex);
        }
        // G11: persistent worker pool with completion-queue bookkeeping.
        // Probes are dispatched bucket-by-bucket and every completion is
        // applied as soon as it arrives, so one slow z3 probe no longer
        // stalls the bookkeeping of finished probes, the next bucket round,
        // or the checkpoint cadence (the previous implementation spawned a
        // fresh thread pool per batch and joined it before any bookkeeping).
        // Per-bucket rounds still advance only when the full round is
        // accounted, and surviving members are rebuilt in the original
        // remaining order, so the proof relation and emitted certificates
        // are unchanged; only the completion order of the bookkeeping
        // differs from the barrier schedule. Cache lookups run on the
        // dispatching thread, so workers execute only the pure oracle call
        // and touch no mutable shared state.
        struct ProbeCompletion {
          ExactProbe probe;
          SemanticProofResult outcome;
          uint8_t cacheHit = 0;
        };
        uint64_t outstanding = 0;
        std::mutex poolMutex;
        std::condition_variable poolCv;
        std::deque<ExactProbe> taskQueue;
        std::deque<ProbeCompletion> completionQueue;
        bool poolShutdown = false;
        const unsigned poolWidth =
            std::max(1u, std::min(result.counterexampleJobs, 1024u));
        std::vector<std::thread> pool;
        pool.reserve(poolWidth);
        for (unsigned worker = 0; worker < poolWidth; ++worker) {
          pool.emplace_back([&] {
            for (;;) {
              ExactProbe task;
              {
                std::unique_lock<std::mutex> lock(poolMutex);
                poolCv.wait(lock, [&] {
                  return poolShutdown || !taskQueue.empty();
                });
                if (poolShutdown)
                  return;
                if (taskQueue.empty())
                  continue; // another worker took the task; wait again
                task = std::move(taskQueue.front());
                taskQueue.pop_front();
              }
              ProbeCompletion completion;
              completion.probe = std::move(task);
              completion.outcome = compareDenotations(
                  *fingerprints.denotations[completion.probe.graphId],
                  *fingerprints.denotations[completion.probe.pivotGraphId]);
              {
                std::lock_guard<std::mutex> lock(poolMutex);
                completionQueue.push_back(std::move(completion));
              }
              poolCv.notify_all();
            }
          });
        }
        auto applyCompletion = [&](ProbeCompletion &completion) {
          const ExactProbe &probe = completion.probe;
          SemanticProofResult &outcome = completion.outcome;
          if (completion.cacheHit == 0) {
            ++result.oracleComparisons;
            // Pair with the ++outstanding in submitProbe: without this
            // decrement the pipeline exit condition
            // (allFinished && outstanding == 0) can never be reached on a
            // fresh (cache-cold) run and the proof stage wedges forever.
            --outstanding;
            --pipelines[probe.bucketIndex].outstanding;
          }
          ++result.exactPostRefinementComparisons;
          SmallVector<unsigned, 1> members;
          if (probe.members.empty())
            members.push_back(probe.graphId);
          else
            members.append(probe.members.begin(), probe.members.end());
          result.keyConsolidationExpanded += members.size();
          for (unsigned member : members) {
            const uint64_t key = pairKey(member, probe.pivotGraphId);
            probeLog('P', probe.bucketIndex,
                     pipelines[probe.bucketIndex].round, probe.pivotGraphId,
                     member, static_cast<int>(outcome.status));
            const bool cachedResolved =
                resolvedProofCacheKeys.contains(key);
            if (cachedResolved)
              ++result.resolvedProofCacheHits;
            else {
              rememberResolvedProof(member, probe.pivotGraphId, outcome);
              if (outcome.status == SemanticProofStatus::Unknown)
                rememberPendingProof(member, probe.pivotGraphId,
                                     outcome.reason);
            }
            if (outcome.status == SemanticProofStatus::Proved &&
                outcome.proof) {
              if (!cachedResolved)
                exactProbeCache.try_emplace(key, outcome);
              ++result.exactPostRefinementProved;
              continue;
            }
            if (!cachedResolved)
              symbolicProbeCache.try_emplace(key, outcome.status);
            pipelines[probe.bucketIndex].roundSurvivors.push_back(member);
          }
        };
        auto submitProbe = [&](ExactProbe probe) {
          // Cache hits complete synchronously on the dispatching thread and
          // never occupy a worker or count as outstanding.
          const uint64_t key = pairKey(probe.graphId, probe.pivotGraphId);
          ProbeCompletion completion;
          completion.probe = std::move(probe);
          if (auto cachedExact = exactProbeCache.find(key);
              cachedExact != exactProbeCache.end()) {
            completion.outcome = cachedExact->second;
            completion.cacheHit =
                loadedResolvedProofCacheKeys.contains(key) ? 1 : 2;
            applyCompletion(completion);
            return;
          }
          auto cachedStatus = symbolicProbeCache.find(key);
          if (cachedStatus != symbolicProbeCache.end() &&
              cachedStatus->second == SemanticProofStatus::Refuted) {
            completion.outcome.status = SemanticProofStatus::Refuted;
            completion.outcome.reason = "reused cached exact refutation";
            completion.cacheHit =
                loadedResolvedProofCacheKeys.contains(key) ? 1 : 2;
            applyCompletion(completion);
            return;
          }
          ++outstanding;
          ++pipelines[completion.probe.bucketIndex].outstanding;
          {
            std::lock_guard<std::mutex> lock(poolMutex);
            taskQueue.push_back(std::move(completion.probe));
          }
          poolCv.notify_one();
        };
        auto advanceRound = [&](unsigned bucketIndex) {
          BucketPipeline &pipe = pipelines[bucketIndex];
          llvm::DenseSet<unsigned> survived;
          for (unsigned member : pipe.roundSurvivors)
            survived.insert(member);
          pipe.remaining.clear();
          for (size_t index = 1; index < pipe.roundMembers.size(); ++index)
            if (survived.count(pipe.roundMembers[index]))
              pipe.remaining.push_back(pipe.roundMembers[index]);
          pipe.roundSurvivors.clear();
          ++pipe.round;
          generateRound(pipe, bucketIndex);
          if (pipe.roundProbes.empty())
            pipe.finished = true;
        };
        const auto pipelineStart = std::chrono::steady_clock::now();
        auto lastProgressReport = pipelineStart;
        while (true) {
          for (unsigned bucketIndex = 0; bucketIndex < pipelines.size();
               ++bucketIndex) {
            BucketPipeline &pipe = pipelines[bucketIndex];
            if (pipe.finished)
              continue;
            if (pipe.roundDispatched) {
              if (pipe.outstanding == 0)
                advanceRound(bucketIndex);
              continue;
            }
            while (pipe.consumed < pipe.roundProbes.size())
              submitProbe(pipe.roundProbes[pipe.consumed++]);
            pipe.roundDispatched = true;
            if (pipe.roundProbes.empty()) {
              // No probes were generated for this bucket (fewer than two
              // members, or the round cap was already reached): the bucket
              // ends here and its remaining members stay untouched, matching
              // the barrier schedule.
              pipe.finished = true;
              continue;
            }
            if (pipe.outstanding == 0)
              advanceRound(bucketIndex);
          }
          bool allFinished = true;
          for (const BucketPipeline &pipe : pipelines)
            if (!pipe.finished) {
              allFinished = false;
              break;
            }
          if (allFinished && outstanding == 0)
            break;
          // Drain every completion currently available.
          for (;;) {
            std::deque<ProbeCompletion> local;
            {
              std::lock_guard<std::mutex> lock(poolMutex);
              local.swap(completionQueue);
            }
            if (local.empty())
              break;
            for (ProbeCompletion &completion : local)
              applyCompletion(completion);
          }
          if (options.shouldStop && options.shouldStop()) {
            {
              std::lock_guard<std::mutex> lock(poolMutex);
              poolShutdown = true;
            }
            poolCv.notify_all();
            for (std::thread &worker : pool)
              worker.join();
            result.interrupted = true;
            return result;
          }
          if (outstanding != 0) {
            std::unique_lock<std::mutex> lock(poolMutex);
            poolCv.wait_for(lock, std::chrono::seconds(30), [&] {
              return !completionQueue.empty();
            });
          }
          // G7: unbuffered progress line so long proof stages expose their
          // live state (llvm::errs() is unbuffered and survives redirects).
          const auto now = std::chrono::steady_clock::now();
          if (now - lastProgressReport >= std::chrono::seconds(30)) {
            lastProgressReport = now;
            unsigned activeBuckets = 0;
            for (const BucketPipeline &pipe : pipelines)
              if (!pipe.finished)
                ++activeBuckets;
            llvm::errs() << "[ags-prove] elapsed_s="
                         << std::chrono::duration_cast<std::chrono::seconds>(
                                now - pipelineStart)
                                .count()
                         << " resolved_pairs="
                         << resolvedProofCacheKeys.size()
                         << " outstanding_probes=" << outstanding
                         << " active_buckets=" << activeBuckets << "\n";
          }
        }
        {
          std::lock_guard<std::mutex> lock(poolMutex);
          poolShutdown = true;
        }
        poolCv.notify_all();
        for (std::thread &worker : pool)
          worker.join();
      } else {
      for (unsigned round = 0; round < kExactProbeClassLimit; ++round) {
        SmallVector<ExactProbe, 0> probes;
        const size_t probesBeforeRound = probes.size();
        uint64_t rawSlotsThisRound = 0;
        for (auto [bucketIndex, representatives] :
             llvm::enumerate(remaining)) {
          if (representatives.empty())
            continue;
          const unsigned pivot = representatives.front();
          llvm::StringMap<unsigned> keySlots;
          for (unsigned index = 1; index < representatives.size();
               ++index) {
            const unsigned member = representatives[index];
            ++rawSlotsThisRound;
            if (options.keyLevelProofMemo) {
              StringRef memberKey = *getStableDenotationKey(member);
              auto found = keySlots.find(memberKey);
              if (found != keySlots.end()) {
                probes[found->second].members.push_back(member);
                continue;
              }
            }
            probes.push_back({static_cast<unsigned>(bucketIndex), member,
                              pivot, {}});
            if (options.keyLevelProofMemo) {
              probes.back().members.push_back(member);
              keySlots[*getStableDenotationKey(member)] =
                  probes.size() - 1;
            }
          }
        }
        if (options.keyLevelProofMemo) {
          result.keyConsolidationRawSlots += rawSlotsThisRound;
          result.keyConsolidationSlots +=
              probes.size() - probesBeforeRound;
        }
        if (probes.empty())
          break;

        std::vector<SmallVector<unsigned, 0>> survivors(active.size());
        for (unsigned begin = 0; begin < probes.size();
             begin += kExactProbeBatchSize) {
          const unsigned count =
              std::min<unsigned>(kExactProbeBatchSize, probes.size() - begin);
          std::vector<SemanticProofResult> outcomes(count);
          std::vector<uint8_t> cacheHits(count, 0);
          parallelForWork(count, result.counterexampleJobs,
                          [&](unsigned localIndex) {
                            const ExactProbe &probe = probes[begin + localIndex];
                            const uint64_t key =
                                pairKey(probe.graphId, probe.pivotGraphId);
                            auto cachedExact = exactProbeCache.find(key);
                            if (cachedExact != exactProbeCache.end()) {
                              outcomes[localIndex] = cachedExact->second;
                              cacheHits[localIndex] =
                                  loadedResolvedProofCacheKeys.contains(key)
                                      ? 1
                                      : 2;
                              return;
                            }
                            auto cachedStatus = symbolicProbeCache.find(key);
                            if (cachedStatus != symbolicProbeCache.end() &&
                                cachedStatus->second ==
                                    SemanticProofStatus::Refuted) {
                              outcomes[localIndex].status =
                                  SemanticProofStatus::Refuted;
                              outcomes[localIndex].reason =
                                  "reused cached exact refutation";
                              cacheHits[localIndex] =
                                  loadedResolvedProofCacheKeys.contains(key)
                                      ? 1
                                      : 2;
                              return;
                            }
                            outcomes[localIndex] = compareDenotations(
                                *fingerprints.denotations[probe.graphId],
                                *fingerprints.denotations[probe.pivotGraphId]);
                          });

          result.oracleComparisons += std::count(
              cacheHits.begin(), cacheHits.end(), static_cast<uint8_t>(0));
          result.exactPostRefinementComparisons += count;
          for (unsigned localIndex = 0; localIndex < count; ++localIndex) {
            const ExactProbe &probe = probes[begin + localIndex];
            SemanticProofResult &outcome = outcomes[localIndex];
            SmallVector<unsigned, 1> members;
            if (probe.members.empty())
              members.push_back(probe.graphId);
            else
              members.append(probe.members.begin(), probe.members.end());
            result.keyConsolidationExpanded += members.size();
            for (unsigned member : members) {
              const uint64_t key = pairKey(member, probe.pivotGraphId);
              probeLog('P', probe.bucketIndex, round, probe.pivotGraphId,
                       member, static_cast<int>(outcome.status));
              const bool cachedResolved =
                  resolvedProofCacheKeys.contains(key);
              if (cachedResolved)
                ++result.resolvedProofCacheHits;
              else {
                rememberResolvedProof(member, probe.pivotGraphId,
                                      outcome);
                if (outcome.status == SemanticProofStatus::Unknown)
                  rememberPendingProof(member, probe.pivotGraphId,
                                       outcome.reason);
              }
              if (outcome.status == SemanticProofStatus::Proved &&
                  outcome.proof) {
                if (!cachedResolved)
                  exactProbeCache.try_emplace(key, outcome);
                ++result.exactPostRefinementProved;
                continue;
              }
              if (!cachedResolved)
                symbolicProbeCache.try_emplace(key, outcome.status);
              survivors[probe.bucketIndex].push_back(member);
            }
          }

          if (options.shouldStop && options.shouldStop()) {
            result.interrupted = true;
            return result;
          }
        }
        remaining = std::move(survivors);
      }
      }
    }

    for (AdaptiveCounterexampleBucket &collision : active)
      completeBucket(collision);
    result.counterexampleModelEvaluationsAvoided =
        eagerModelEvaluations - result.counterexampleModelEvaluations;
  }

  if (canUseSemanticQuotient) {
    result.usedSemanticQuotient = true;
    result.candidatePairs = fingerprints.proofCandidatePairsAfter;
    // G7b: unbuffered progress lines for the quotient phase.
    const auto quotientStart = std::chrono::steady_clock::now();
    std::mutex quotientReportMutex;
    auto lastQuotientReport = quotientStart;
    std::atomic<uint64_t> quotientTested{0};
    std::atomic<uint64_t> quotientProved{0};
    std::atomic<uint64_t> quotientUnknown{0};
    std::atomic<uint64_t> quotientRefuted{0};
    constexpr unsigned kQuotientBatchSize = 8192;
    auto reportQuotientProgress =
        [&](const char *phase, unsigned bucketIndex, unsigned groupIndex,
            unsigned groupCount, unsigned closureRoots) {
          const auto now = std::chrono::steady_clock::now();
          std::unique_lock<std::mutex> lock(quotientReportMutex,
                                            std::try_to_lock);
          if (!lock || now - lastQuotientReport < std::chrono::seconds(30))
            return;
          lastQuotientReport = now;
          llvm::errs() << "[ags-quotient] phase=" << phase
                       << " bucket=" << bucketIndex << "/"
                       << fingerprints.buckets.size() << " group="
                       << groupIndex << "/" << groupCount
                       << " closure_roots=" << closureRoots
                       << " tested=" << quotientTested.load(std::memory_order_relaxed)
                       << " proved=" << quotientProved.load(std::memory_order_relaxed)
                       << " unknown=" << quotientUnknown.load(std::memory_order_relaxed)
                       << " refuted=" << quotientRefuted.load(std::memory_order_relaxed)
                       << " cache_hits=" << result.resolvedProofCacheHits
                       << " elapsed_s="
                       << std::chrono::duration_cast<std::chrono::seconds>(
                              now - quotientStart)
                              .count()
                       << "\n";
        };

    struct BucketQuotientResult {
      std::vector<OfflineSemanticProofPair> pairs;
      uint64_t semanticQuotientGroups = 0;
      uint64_t semanticQuotientClasses = 0;
      uint64_t provedPairs = 0;
      uint64_t transitivelyProvedPairs = 0;
      uint64_t unknownPairs = 0;
      uint64_t refutedPairs = 0;
      uint64_t counterexampleRefutedPairs = 0;
      uint64_t oracleComparisons = 0;
      bool interrupted = false;
    };

    const bool useParallelClosure = options.parallelSemanticClosure &&
                                    !options.parallelSemanticQuotient;

    auto processBucket = [&](unsigned quotientBucketIndex,
                             const OfflineSemanticFingerprintBucket &bucket,
                             BucketQuotientResult &bucketRes) {
      llvm::DenseMap<uint64_t, SemanticProofStatus> localSymbolicCache;

      struct SemanticGroup {
        unsigned stableGroupId = std::numeric_limits<unsigned>::max();
        std::string key;
        std::vector<unsigned> graphIds;
      };
      std::vector<SemanticGroup> groups;
      bool hasExactGroupIds =
          fingerprints.exactDenotationGroupIds.size() ==
          fingerprints.denotations.size();
      if (hasExactGroupIds)
        for (unsigned graphId : bucket.graphIds)
          if (graphId >= fingerprints.exactDenotationGroupIds.size() ||
              fingerprints.exactDenotationGroupIds[graphId] ==
                  std::numeric_limits<unsigned>::max()) {
            hasExactGroupIds = false;
            break;
          }
      if (hasExactGroupIds) {
        llvm::DenseMap<unsigned, unsigned> localGroupIndices;
        groups.reserve(bucket.graphIds.size());
        for (unsigned graphId : bucket.graphIds) {
          const unsigned stableGroupId =
              fingerprints.exactDenotationGroupIds[graphId];
          auto [entry, inserted] =
              localGroupIndices.try_emplace(stableGroupId, groups.size());
          if (inserted)
            groups.push_back({stableGroupId, {}, {}});
          groups[entry->second].graphIds.push_back(graphId);
        }
      } else {
        // Compatibility path for focused tests and external callers that
        // construct fingerprint results directly instead of using the
        // production fingerprinter.
        llvm::StringMap<std::vector<unsigned>> graphsByDenotation;
        for (unsigned graphId : bucket.graphIds)
          graphsByDenotation[*getStableDenotationKey(graphId)]
              .push_back(graphId);
        groups.reserve(graphsByDenotation.size());
        for (auto &entry : graphsByDenotation)
          groups.push_back(
              {std::numeric_limits<unsigned>::max(), entry.getKey().str(),
               std::move(entry.getValue())});
      }
      llvm::sort(groups, [](const SemanticGroup &lhs,
                            const SemanticGroup &rhs) {
        if (lhs.stableGroupId != std::numeric_limits<unsigned>::max() &&
            rhs.stableGroupId != std::numeric_limits<unsigned>::max())
          return lhs.stableGroupId < rhs.stableGroupId;
        return lhs.key < rhs.key;
      });
      // (c) The in-group representative is graphIds.front(); canonicalize
      // the member order so it is always the smallest graph id, whatever
      // order the upstream buckets happened to carry.
      if (options.canonicalQuotientMerge)
        for (SemanticGroup &group : groups)
          llvm::sort(group.graphIds);
      bucketRes.semanticQuotientGroups += groups.size();

      std::vector<unsigned> parent(groups.size());
      for (unsigned index = 0; index < parent.size(); ++index)
        parent[index] = index;
      auto findRoot = [&](unsigned id) {
        unsigned root = id;
        while (parent[root] != root)
          root = parent[root];
        while (parent[id] != id) {
          unsigned next = parent[id];
          parent[id] = root;
          id = next;
        }
        return root;
      };
      // (c) Union-find merge. Legacy schedule: the caller's lhs keeps the
      // root, matching both the incremental pass (the new group wins) and
      // the closure pass (the earlier-visited root wins), byte-identically.
      // With canonicalQuotientMerge the root is always the smaller group
      // index (union-by-min), so the class representative
      // groups[root].graphIds.front() is a pure function of class
      // membership and never of merge order or worker completion timing.
      auto unite = [&](unsigned lhs, unsigned rhs) {
        unsigned lhsRoot = findRoot(lhs);
        unsigned rhsRoot = findRoot(rhs);
        if (lhsRoot == rhsRoot)
          return false;
        if (options.canonicalQuotientMerge && lhsRoot > rhsRoot)
          std::swap(lhsRoot, rhsRoot);
        parent[rhsRoot] = lhsRoot;
        return true;
      };

      // A concrete signature mismatch is already a replayable counterexample
      // for every graph represented by the two semantic groups.  Partition
      // the quadratic symbolic search by that signature instead of merely
      // checking the signature after visiting every pair.  A missing
      // signature remains conservative and is compared with every earlier
      // group; equal signatures still require the symbolic oracle below.
      std::vector<std::optional<std::string>> groupCounterexampleSignatures(
          groups.size());
      if (options.additionalCounterexampleModels != 0)
        for (unsigned groupIndex = 0; groupIndex < groups.size(); ++groupIndex) {
          const CachedCounterexampleFingerprint &fingerprint =
              getCounterexampleFingerprint(groups[groupIndex].graphIds.front());
          if (fingerprint.signature)
            groupCounterexampleSignatures[groupIndex] = *fingerprint.signature;
        }
      llvm::StringMap<SmallVector<unsigned, 8>> priorGroupsBySignature;
      SmallVector<unsigned, 8> priorGroupsWithoutSignature;

      const uint64_t provedBeforeBucket = bucketRes.provedPairs;
      for (unsigned groupIndex = 0; groupIndex < groups.size(); ++groupIndex) {
        SemanticGroup &group = groups[groupIndex];
        const unsigned representative = group.graphIds.front();

        // The stable key is an exact normalized denotation key. Retain a
        // certificate edge from its representative to every member so the
        // persistent e-class store can replay the complete spanning forest.
        if (group.graphIds.size() > 1) {
          if (shouldStop()) {
            bucketRes.interrupted = true;
            return;
          }
          // Fingerprinting formed this group only after an exact structural
          // comparison of normalized denotations. The oracle still constructs
          // the replayable certificate, but parsing and replaying that same
          // freshly serialized certificate here adds no proof power. Generic
          // cross-group equalities retain the full serialization replay below.
          PairEvaluation evidence = evaluatePair(
              representative, group.graphIds[1],
              /*replaySerializedCertificate=*/false, &localSymbolicCache,
              &bucketRes.oracleComparisons);
          if (evidence.pair.status != SemanticProofStatus::Proved) {
            // Equal normalized keys must be reflexively provable. Fail closed
            // if proof construction or replay ever violates that invariant.
            evidence.pair.status = SemanticProofStatus::Unknown;
            if (evidence.pair.reason.empty())
              evidence.pair.reason =
                  "equal normalized denotations were not provably equal";
            retainGraphKeys(evidence.pair);
            bucketRes.pairs.push_back(std::move(evidence.pair));
            ++bucketRes.unknownPairs;
            return;
          }
          auto sharedCertificate = std::make_shared<const std::string>(
              std::move(evidence.pair.proofCertificate));
          for (unsigned memberIndex = 1; memberIndex < group.graphIds.size();
               ++memberIndex) {
            if (shouldStop()) {
              bucketRes.interrupted = true;
              return;
            }
            OfflineSemanticProofPair pair;
            pair.lhsGraphId = representative;
            pair.rhsGraphId = group.graphIds[memberIndex];
            pair.status = SemanticProofStatus::Proved;
            pair.proofHash = evidence.pair.proofHash;
            pair.sharedProofCertificate = sharedCertificate;
            pair.reason = evidence.pair.reason;
            retainGraphKeys(pair);
            bucketRes.pairs.push_back(std::move(pair));
            ++bucketRes.provedPairs;
          }
        }

        // A new semantic group may bridge several previously distinct proof
        // classes. Compare it with every current representative and keep one
        // replayable edge for each class that it joins.
        SmallVector<unsigned, 16> previousCandidates;
        if (groupCounterexampleSignatures[groupIndex]) {
          auto sameSignature = priorGroupsBySignature.find(
              *groupCounterexampleSignatures[groupIndex]);
          if (sameSignature != priorGroupsBySignature.end())
            previousCandidates.append(sameSignature->second.begin(),
                                      sameSignature->second.end());
          previousCandidates.append(priorGroupsWithoutSignature.begin(),
                                    priorGroupsWithoutSignature.end());
        } else {
          previousCandidates.reserve(groupIndex);
          for (unsigned previous = 0; previous < groupIndex; ++previous)
            previousCandidates.push_back(previous);
        }
        llvm::DenseSet<unsigned> comparedRoots;
        if (!useParallelClosure) {
          for (unsigned previous : previousCandidates) {
            unsigned previousRoot = findRoot(previous);
            unsigned currentRoot = findRoot(groupIndex);
            if (previousRoot == currentRoot ||
                !comparedRoots.insert(previousRoot).second)
              continue;
            if (shouldStop()) {
              bucketRes.interrupted = true;
              return;
            }
            quotientTested.fetch_add(1, std::memory_order_relaxed);
            reportQuotientProgress("incremental", quotientBucketIndex,
                                   groupIndex, groups.size(), 0);
            PairEvaluation evaluation = evaluatePair(
                representative, groups[previousRoot].graphIds.front(),
                /*replaySerializedCertificate=*/true, &localSymbolicCache,
                &bucketRes.oracleComparisons);
            if (evaluation.pair.status == SemanticProofStatus::Proved) {
              quotientProved.fetch_add(1, std::memory_order_relaxed);
            } else if (evaluation.pair.status ==
                       SemanticProofStatus::Unknown) {
              quotientUnknown.fetch_add(1, std::memory_order_relaxed);
            } else {
              quotientRefuted.fetch_add(1, std::memory_order_relaxed);
            }
            if (evaluation.pair.status != SemanticProofStatus::Proved)
              continue;
            retainGraphKeys(evaluation.pair);
            bucketRes.pairs.push_back(std::move(evaluation.pair));
            ++bucketRes.provedPairs;
            // (c) canonical merge: legacy keeps the new group as the class
            // root; canonicalQuotientMerge pins the root to the smallest
            // group index so the class representative never depends on
            // merge order.
            unite(groupIndex, previousRoot);
          }
        } else {
          // G12: evaluate the group's candidate comparisons in bounded
          // parallel chunks, then replay the serial decision procedure
          // against the precomputed outcomes. Roots merge but never split
          // during the replay, so every visited candidate was snapshotted
          // unless its representative changed through a mid-chunk merge;
          // those fall back to the serial oracle path and stay
          // byte-identical to the serial schedule.
          if (options.additionalCounterexampleModels != 0) {
            getCounterexampleFingerprint(representative);
            for (unsigned previous : previousCandidates)
              getCounterexampleFingerprint(
                  groups[findRoot(previous)].graphIds.front());
          }
          for (unsigned chunkBegin = 0;
               chunkBegin < previousCandidates.size();
               chunkBegin += kQuotientBatchSize) {
            const unsigned chunkEnd =
                std::min<unsigned>(previousCandidates.size(),
                                   chunkBegin + kQuotientBatchSize);
            llvm::DenseSet<unsigned> chunkRoots;
            SmallVector<unsigned, 16> chunkCandidates;
            SmallVector<unsigned, 16> chunkReps;
            for (unsigned index = chunkBegin; index < chunkEnd; ++index) {
              const unsigned previousRoot =
                  findRoot(previousCandidates[index]);
              const unsigned currentRoot = findRoot(groupIndex);
              if (previousRoot == currentRoot ||
                  !chunkRoots.insert(previousRoot).second)
                continue;
              chunkCandidates.push_back(previousCandidates[index]);
              chunkReps.push_back(groups[previousRoot].graphIds.front());
            }
            if (chunkReps.empty())
              continue;
            std::vector<PairOutcome> chunkOutcomes(chunkReps.size());
            parallelForWork(
                chunkReps.size(), result.counterexampleJobs,
                [&](unsigned index) {
                  chunkOutcomes[index] = computePairOutcome(
                      representative, chunkReps[index], &localSymbolicCache);
                });
            if (shouldStop()) {
              bucketRes.interrupted = true;
              return;
            }
            llvm::DenseMap<uint64_t, PairOutcome> chunkMap;
            for (unsigned index = 0; index < chunkReps.size(); ++index)
              chunkMap.try_emplace(pairKey(representative, chunkReps[index]),
                                   std::move(chunkOutcomes[index]));
            for (unsigned previous : chunkCandidates) {
              unsigned previousRoot = findRoot(previous);
              unsigned currentRoot = findRoot(groupIndex);
              if (previousRoot == currentRoot ||
                  !comparedRoots.insert(previousRoot).second)
                continue;
              if (shouldStop()) {
                bucketRes.interrupted = true;
                return;
              }
              const unsigned previousRepresentative =
                  groups[previousRoot].graphIds.front();
              PairEvaluation evaluation;
              auto foundOutcome = chunkMap.find(
                  pairKey(representative, previousRepresentative));
              if (foundOutcome != chunkMap.end()) {
                evaluation = finishPairEvaluation(
                    representative, previousRepresentative,
                    foundOutcome->second, /*replaySerializedCertificate=*/true,
                    &localSymbolicCache, &bucketRes.oracleComparisons);
              } else {
                quotientTested.fetch_add(1, std::memory_order_relaxed);
                evaluation = evaluatePair(
                    representative, previousRepresentative,
                    /*replaySerializedCertificate=*/true, &localSymbolicCache,
                    &bucketRes.oracleComparisons);
              }
              if (evaluation.pair.status == SemanticProofStatus::Proved) {
                quotientProved.fetch_add(1, std::memory_order_relaxed);
              } else if (evaluation.pair.status ==
                         SemanticProofStatus::Unknown) {
                quotientUnknown.fetch_add(1, std::memory_order_relaxed);
              } else {
                quotientRefuted.fetch_add(1, std::memory_order_relaxed);
              }
              if (evaluation.pair.status != SemanticProofStatus::Proved)
                continue;
              retainGraphKeys(evaluation.pair);
              bucketRes.pairs.push_back(std::move(evaluation.pair));
              ++bucketRes.provedPairs;
              unite(groupIndex, previousRoot);
            }
            reportQuotientProgress("incremental", quotientBucketIndex,
                                   groupIndex, groups.size(), 0);
          }
        }
        if (groupCounterexampleSignatures[groupIndex])
          priorGroupsBySignature[*groupCounterexampleSignatures[groupIndex]]
              .push_back(groupIndex);
        else
          priorGroupsWithoutSignature.push_back(groupIndex);
      }

      // The incremental pass above compares a new group with one current
      // representative per reachable proof class.  A proof discovered late
      // in the bucket can change those representatives and expose another
      // equality that was not in an earlier group's candidate frontier.  Run
      // a generic fixed-point closure before multiplicity accounting so the
      // final class-class classifier can never discover a missing equality.
      // Concrete signatures remain a sound negative partition; pairs with a
      // shared (or unavailable) signature still go through the exact oracle.
      constexpr unsigned kMaximumTransientClosureRetries = 3;
      unsigned transientClosureRetries = 0;
      bool retryResidualPairs = false;
      llvm::DenseSet<uint64_t> retriedPairs;
      auto retryClosurePair = [&](PairEvaluation closure) {
        if (retryResidualPairs &&
            closure.pair.status == SemanticProofStatus::Unknown &&
            retriedPairs.insert(pairKey(closure.pair.lhsGraphId,
                                        closure.pair.rhsGraphId)).second)
          return retryUnknownPair(std::move(closure), &localSymbolicCache,
                                  &bucketRes.oracleComparisons);
        return closure;
      };
      bool continueProofClassClosure = true;
      while (continueProofClassClosure) {
        bool mergedProofClasses = false;
        bool sawUnknownProofClass = false;
        SmallVector<unsigned, 16> closureRoots;
        std::vector<unsigned> closureRepresentatives(groups.size(), 0);
        std::vector<bool> hasClosureRepresentative(groups.size(), false);
        for (unsigned groupIndex = 0; groupIndex < groups.size(); ++groupIndex) {
          unsigned root = findRoot(groupIndex);
          if (!hasClosureRepresentative[root]) {
            closureRepresentatives[root] =
                groups[groupIndex].graphIds.front();
            hasClosureRepresentative[root] = true;
          }
        }
        for (unsigned root = 0; root < groups.size(); ++root)
          if (hasClosureRepresentative[root])
            closureRoots.push_back(root);

        if (!useParallelClosure)
          for (size_t lhsIndex = 0; lhsIndex < closureRoots.size(); ++lhsIndex)
            for (size_t rhsIndex = lhsIndex + 1;
                 rhsIndex < closureRoots.size(); ++rhsIndex) {
              unsigned lhsRoot = findRoot(closureRoots[lhsIndex]);
              unsigned rhsRoot = findRoot(closureRoots[rhsIndex]);
              if (lhsRoot == rhsRoot)
                continue;
              if (shouldStop()) {
                bucketRes.interrupted = true;
                return;
              }

              const unsigned lhsRepresentative =
                  closureRepresentatives[lhsRoot];
              const unsigned rhsRepresentative =
                  closureRepresentatives[rhsRoot];
              if (options.additionalCounterexampleModels != 0) {
                const CachedCounterexampleFingerprint &lhsFingerprint =
                    getCounterexampleFingerprint(lhsRepresentative);
                const CachedCounterexampleFingerprint &rhsFingerprint =
                    getCounterexampleFingerprint(rhsRepresentative);
                if (lhsFingerprint.signature && rhsFingerprint.signature &&
                    *lhsFingerprint.signature != *rhsFingerprint.signature)
                  continue;
              }

              quotientTested.fetch_add(1, std::memory_order_relaxed);
              reportQuotientProgress("closure", quotientBucketIndex, 0,
                                     groups.size(), closureRoots.size());
              PairEvaluation closure = evaluatePair(
                  lhsRepresentative, rhsRepresentative,
                  /*replaySerializedCertificate=*/true, &localSymbolicCache,
                  &bucketRes.oracleComparisons);
              closure = retryClosurePair(std::move(closure));
              if (closure.pair.status == SemanticProofStatus::Unknown) {
                quotientUnknown.fetch_add(1, std::memory_order_relaxed);
                sawUnknownProofClass = true;
                continue;
              }
              if (closure.pair.status != SemanticProofStatus::Proved) {
                quotientRefuted.fetch_add(1, std::memory_order_relaxed);
                continue;
              }
              quotientProved.fetch_add(1, std::memory_order_relaxed);
              retainGraphKeys(closure.pair);
              bucketRes.pairs.push_back(std::move(closure.pair));
              ++bucketRes.provedPairs;
              if (unite(lhsRoot, rhsRoot))
                mergedProofClasses = true;
            }
        if (useParallelClosure) {
          // G12: replay the serial closure decision procedure in bounded
          // windows. Each window snapshots its root-distinct candidate pairs
          // at the current union-find state, evaluates the outcomes
          // concurrently (workers only read the probe caches and
          // precomputed counterexample fingerprints), and then replays the
          // serial visit order against those outcomes. Roots merge but
          // never split, so every root-distinct pair the replay visits was
          // snapshotted; pairs whose representatives changed through
          // mid-window merges fall back to the serial oracle path and stay
          // byte-identical to the serial schedule.
          if (options.additionalCounterexampleModels != 0)
            for (unsigned root : closureRoots)
              getCounterexampleFingerprint(closureRepresentatives[root]);
          size_t windowBegin = 0;
          while (windowBegin < closureRoots.size()) {
            SmallVector<unsigned, 64> windowLhsReps;
            SmallVector<unsigned, 64> windowRhsReps;
            size_t windowEnd = windowBegin;
            unsigned windowPairs = 0;
            size_t lhsIndex = windowBegin;
            for (; lhsIndex < closureRoots.size(); ++lhsIndex) {
              const unsigned lhsRoot = findRoot(closureRoots[lhsIndex]);
              size_t rhsIndex = lhsIndex + 1;
              for (; rhsIndex < closureRoots.size(); ++rhsIndex) {
                if (windowPairs >= kQuotientBatchSize)
                  break;
                const unsigned rhsRoot = findRoot(closureRoots[rhsIndex]);
                if (lhsRoot == rhsRoot)
                  continue;
                // G12b: mirror the serial closure's counterexample-signature
                // filter here. Without it every window speculatively evaluates
                // the full quadratic candidate set on the oracle even though
                // the replay discards signature-differing pairs, which turns
                // large closures (thousands of roots) into a multi-hour grind
                // the serial schedule finishes in seconds. Pairs whose
                // representatives change through a mid-window merge are not
                // in the window map, and the replay falls back to the live
                // oracle for them, so byte-identity is preserved.
                if (options.additionalCounterexampleModels != 0) {
                  const CachedCounterexampleFingerprint &windowLhsFingerprint =
                      getCounterexampleFingerprint(
                          closureRepresentatives[lhsRoot]);
                  const CachedCounterexampleFingerprint &windowRhsFingerprint =
                      getCounterexampleFingerprint(
                          closureRepresentatives[rhsRoot]);
                  if (windowLhsFingerprint.signature &&
                      windowRhsFingerprint.signature &&
                      *windowLhsFingerprint.signature !=
                          *windowRhsFingerprint.signature)
                    continue;
                }
                windowLhsReps.push_back(closureRepresentatives[lhsRoot]);
                windowRhsReps.push_back(closureRepresentatives[rhsRoot]);
                ++windowPairs;
              }
              if (windowPairs >= kQuotientBatchSize &&
                  rhsIndex < closureRoots.size()) {
                // The cap cut this row short: exclude it from the window so
                // the replay never visits pairs that were not snapshotted.
                break;
              }
              windowEnd = lhsIndex + 1;
            }
            if (!windowLhsReps.empty()) {
              std::vector<PairOutcome> windowOutcomes(windowLhsReps.size());
              parallelForWork(
                  windowLhsReps.size(), result.counterexampleJobs,
                  [&](unsigned index) {
                    windowOutcomes[index] = computePairOutcome(
                        windowLhsReps[index], windowRhsReps[index],
                        &localSymbolicCache);
                  });
              if (shouldStop()) {
                bucketRes.interrupted = true;
                return;
              }
              llvm::DenseMap<uint64_t, PairOutcome> windowMap;
              for (unsigned index = 0; index < windowLhsReps.size(); ++index)
                windowMap.try_emplace(
                    pairKey(windowLhsReps[index], windowRhsReps[index]),
                    std::move(windowOutcomes[index]));
              for (size_t lhsIndex = windowBegin; lhsIndex < windowEnd;
                   ++lhsIndex)
                for (size_t rhsIndex = lhsIndex + 1;
                     rhsIndex < closureRoots.size(); ++rhsIndex) {
                  unsigned lhsRoot = findRoot(closureRoots[lhsIndex]);
                  unsigned rhsRoot = findRoot(closureRoots[rhsIndex]);
                  if (lhsRoot == rhsRoot)
                    continue;
                  if (shouldStop()) {
                    bucketRes.interrupted = true;
                    return;
                  }
                  const unsigned lhsRepresentative =
                      closureRepresentatives[lhsRoot];
                  const unsigned rhsRepresentative =
                      closureRepresentatives[rhsRoot];
                  if (options.additionalCounterexampleModels != 0) {
                    const CachedCounterexampleFingerprint &lhsFingerprint =
                        getCounterexampleFingerprint(lhsRepresentative);
                    const CachedCounterexampleFingerprint &rhsFingerprint =
                        getCounterexampleFingerprint(rhsRepresentative);
                    if (lhsFingerprint.signature &&
                        rhsFingerprint.signature &&
                        *lhsFingerprint.signature !=
                            *rhsFingerprint.signature)
                      continue;
                  }
                  PairEvaluation closure;
                  auto foundOutcome = windowMap.find(
                      pairKey(lhsRepresentative, rhsRepresentative));
                  if (foundOutcome != windowMap.end()) {
                    closure = finishPairEvaluation(
                        lhsRepresentative, rhsRepresentative,
                        foundOutcome->second,
                        /*replaySerializedCertificate=*/true,
                        &localSymbolicCache, &bucketRes.oracleComparisons);
                  } else {
                    quotientTested.fetch_add(1, std::memory_order_relaxed);
                    closure = evaluatePair(
                        lhsRepresentative, rhsRepresentative,
                        /*replaySerializedCertificate=*/true,
                        &localSymbolicCache, &bucketRes.oracleComparisons);
                  }
                  closure = retryClosurePair(std::move(closure));
                  if (closure.pair.status ==
                      SemanticProofStatus::Unknown) {
                    quotientUnknown.fetch_add(1, std::memory_order_relaxed);
                    sawUnknownProofClass = true;
                    continue;
                  }
                  if (closure.pair.status !=
                      SemanticProofStatus::Proved) {
                    quotientRefuted.fetch_add(1, std::memory_order_relaxed);
                    continue;
                  }
                  quotientProved.fetch_add(1, std::memory_order_relaxed);
                  retainGraphKeys(closure.pair);
                  bucketRes.pairs.push_back(std::move(closure.pair));
                  ++bucketRes.provedPairs;
                  if (unite(lhsRoot, rhsRoot))
                    mergedProofClasses = true;
                }
            }
            reportQuotientProgress("closure", quotientBucketIndex, 0,
                                   groups.size(), closureRoots.size());
            windowBegin = windowEnd;
          }
        }
        if (mergedProofClasses) {
          transientClosureRetries = 0;
          continue;
        }
        if (sawUnknownProofClass && options.residualProofOracle &&
            !retryResidualPairs) {
          retryResidualPairs = true;
          continue;
        }
        continueProofClassClosure =
            sawUnknownProofClass && !retryResidualPairs &&
            transientClosureRetries++ < kMaximumTransientClosureRetries;
      }

      std::vector<uint64_t> classGraphCounts(groups.size(), 0);
      std::vector<unsigned> classRepresentatives(groups.size(), 0);
      std::vector<bool> hasRepresentative(groups.size(), false);
      for (unsigned groupIndex = 0; groupIndex < groups.size(); ++groupIndex) {
        unsigned root = findRoot(groupIndex);
        classGraphCounts[root] += groups[groupIndex].graphIds.size();
        if (!hasRepresentative[root]) {
          classRepresentatives[root] = groups[groupIndex].graphIds.front();
          hasRepresentative[root] = true;
        }
      }
      SmallVector<unsigned, 16> classRoots;
      uint64_t logicallyProved = 0;
      for (unsigned root = 0; root < groups.size(); ++root)
        if (hasRepresentative[root]) {
          classRoots.push_back(root);
          logicallyProved += chooseTwo(classGraphCounts[root]);
        }
      bucketRes.semanticQuotientClasses += classRoots.size();
      const uint64_t directProofs = bucketRes.provedPairs - provedBeforeBucket;
      if (logicallyProved < directProofs) {
        bucketRes.interrupted = true;
        return;
      }
      bucketRes.transitivelyProvedPairs += logicallyProved - directProofs;

      // Representatives of the final proof classes cannot be equal.  Compute
      // different-signature Cartesian products arithmetically, then invoke the
      // symbolic oracle only within one signature bucket or for a class whose
      // concrete signature could not be evaluated.  Equality of every member
      // with its representative makes each multiplied tri-state count sound.
      struct SignedClassBucket {
        std::string signature;
        SmallVector<unsigned, 8> roots;
        uint64_t graphCount = 0;
      };
      SmallVector<SignedClassBucket, 16> signedClassBuckets;
      llvm::StringMap<unsigned> signedClassBucketIndices;
      std::vector<std::optional<std::string>> classSignatures(classRoots.size());
      for (size_t classIndex = 0; classIndex < classRoots.size(); ++classIndex) {
        unsigned root = classRoots[classIndex];
        if (options.additionalCounterexampleModels != 0) {
          const CachedCounterexampleFingerprint &fingerprint =
              getCounterexampleFingerprint(classRepresentatives[root]);
          if (fingerprint.signature)
            classSignatures[classIndex] = *fingerprint.signature;
        }
        if (!classSignatures[classIndex])
          continue;
        auto [entry, inserted] = signedClassBucketIndices.try_emplace(
            *classSignatures[classIndex], signedClassBuckets.size());
        if (inserted)
          signedClassBuckets.push_back(
              {*classSignatures[classIndex], {}, 0});
        SignedClassBucket &bucket = signedClassBuckets[entry->second];
        bucket.roots.push_back(root);
        bucket.graphCount += classGraphCounts[root];
      }

      uint64_t previousSignedGraphCount = 0;
      for (const SignedClassBucket &bucket : signedClassBuckets) {
        uint64_t counterexamplePairs =
            previousSignedGraphCount * bucket.graphCount;
        bucketRes.refutedPairs += counterexamplePairs;
        bucketRes.counterexampleRefutedPairs += counterexamplePairs;
        previousSignedGraphCount += bucket.graphCount;
      }

      auto classifyClassPair = [&](unsigned lhsRoot, unsigned rhsRoot) {
        PairEvaluation evaluation = evaluatePair(
            classRepresentatives[lhsRoot], classRepresentatives[rhsRoot],
            /*replaySerializedCertificate=*/true, &localSymbolicCache,
            &bucketRes.oracleComparisons);
        uint64_t multiplicity =
            classGraphCounts[lhsRoot] * classGraphCounts[rhsRoot];
        switch (evaluation.pair.status) {
        case SemanticProofStatus::Proved:
          // The class-building pass compared every pair that survived the
          // concrete partition. A proved result here means it missed a merge;
          // never publish such a partial relation as complete.
          evaluation.pair.status = SemanticProofStatus::Unknown;
          evaluation.pair.reason =
              "semantic quotient missed a provable class merge";
          [[fallthrough]];
        case SemanticProofStatus::Unknown:
          bucketRes.unknownPairs += multiplicity;
          retainGraphKeys(evaluation.pair);
          bucketRes.pairs.push_back(std::move(evaluation.pair));
          break;
        case SemanticProofStatus::Refuted:
          bucketRes.refutedPairs += multiplicity;
          if (evaluation.counterexampleRefuted)
            bucketRes.counterexampleRefutedPairs += multiplicity;
          break;
        }
      };

      for (const SignedClassBucket &bucket : signedClassBuckets)
        for (size_t lhs = 0; lhs < bucket.roots.size(); ++lhs)
          for (size_t rhs = lhs + 1; rhs < bucket.roots.size(); ++rhs) {
            if (shouldStop()) {
              bucketRes.interrupted = true;
              return;
            }
            classifyClassPair(bucket.roots[lhs], bucket.roots[rhs]);
          }

      // A class without a concrete signature may equal any other class.  Keep
      // the conservative all-pairs behavior for it, while visiting two
      // unsigned classes only once.
      for (size_t lhs = 0; lhs < classRoots.size(); ++lhs) {
        if (classSignatures[lhs])
          continue;
        for (size_t rhs = 0; rhs < classRoots.size(); ++rhs) {
          if (rhs == lhs || (!classSignatures[rhs] && rhs < lhs))
            continue;
          if (shouldStop()) {
            bucketRes.interrupted = true;
            return;
          }
          classifyClassPair(classRoots[lhs], classRoots[rhs]);
        }
      }
    };

    auto mergeBucketResult = [&](BucketQuotientResult &bRes) {
      if (bRes.interrupted)
        result.interrupted = true;
      result.semanticQuotientGroups += bRes.semanticQuotientGroups;
      result.semanticQuotientClasses += bRes.semanticQuotientClasses;
      result.provedPairs += bRes.provedPairs;
      result.transitivelyProvedPairs += bRes.transitivelyProvedPairs;
      result.unknownPairs += bRes.unknownPairs;
      result.refutedPairs += bRes.refutedPairs;
      result.counterexampleRefutedPairs += bRes.counterexampleRefutedPairs;
      result.oracleComparisons += bRes.oracleComparisons;
      result.pairs.insert(result.pairs.end(),
                          std::make_move_iterator(bRes.pairs.begin()),
                          std::make_move_iterator(bRes.pairs.end()));
    };

    if (!options.parallelSemanticQuotient) {
      for (auto [quotientBucketIndex, bucket] :
           llvm::enumerate(fingerprints.buckets)) {
        if (bucket.graphIds.size() < 2)
          continue;
        BucketQuotientResult bucketRes;
        processBucket(quotientBucketIndex, bucket, bucketRes);
        mergeBucketResult(bucketRes);
        if (result.interrupted)
          return result;
      }
    } else {
      SmallVector<unsigned, 0> activeBucketIndices;
      activeBucketIndices.reserve(fingerprints.buckets.size());
      for (auto [index, bucket] : llvm::enumerate(fingerprints.buckets)) {
        if (bucket.graphIds.size() >= 2)
          activeBucketIndices.push_back(index);
      }
      // Longest-Processing-Time-first (LPT) scheduling: order largest
      // buckets first so heavy buckets start immediately and worker fleet
      // finishes small buckets without tail latency.
      llvm::sort(activeBucketIndices, [&](unsigned lhs, unsigned rhs) {
        return fingerprints.buckets[lhs].graphIds.size() >
               fingerprints.buckets[rhs].graphIds.size();
      });

      std::vector<BucketQuotientResult> bucketResults(
          fingerprints.buckets.size());
      parallelForWork(
          activeBucketIndices.size(), result.counterexampleJobs,
          [&](unsigned activeIndex) {
            unsigned quotientBucketIndex = activeBucketIndices[activeIndex];
            const auto &bucket = fingerprints.buckets[quotientBucketIndex];
            processBucket(quotientBucketIndex, bucket,
                          bucketResults[quotientBucketIndex]);
          });

      for (BucketQuotientResult &bRes : bucketResults) {
        mergeBucketResult(bRes);
      }
      if (result.interrupted)
        return result;
    }

    result.processedPairs = result.candidatePairs;
    if (result.provedPairs + result.transitivelyProvedPairs +
            result.refutedPairs + result.unknownPairs !=
        result.candidatePairs)
      result.interrupted = true;
    return result;
  }

  llvm::DenseSet<uint64_t> candidates;
  for (const OfflineSemanticFingerprintBucket &bucket : fingerprints.buckets)
    for (size_t lhs = 0; lhs < bucket.graphIds.size(); ++lhs)
      for (size_t rhs = lhs + 1; rhs < bucket.graphIds.size(); ++rhs) {
        if (shouldStop()) {
          result.candidatePairs = fingerprints.proofCandidatePairsAfter;
          return result;
        }
        candidates.insert(pairKey(bucket.graphIds[lhs], bucket.graphIds[rhs]));
      }

  // Wildcards cannot be rejected by fingerprint. Compare them with every
  // graph of the same result type, de-duplicating wildcard/wildcard pairs.
  for (unsigned wildcard : fingerprints.wildcardGraphIds) {
    if (wildcard >= graphs.size())
      continue;
    for (const OfflineTypedGraph &graph : graphs) {
      if (shouldStop()) {
        result.candidatePairs = fingerprints.proofCandidatePairsAfter;
        return result;
      }
      if (graph.id == wildcard || graph.resultType != graphs[wildcard].resultType)
        continue;
      candidates.insert(pairKey(wildcard, graph.id));
    }
  }

  std::vector<uint64_t> orderedCandidates(candidates.begin(), candidates.end());
  result.candidatePairs = orderedCandidates.size();
  llvm::sort(orderedCandidates);
  std::vector<unsigned> provedParent(graphs.size());
  for (unsigned id = 0; id < provedParent.size(); ++id)
    provedParent[id] = id;
  auto findProvedRoot = [&](unsigned id) {
    unsigned root = id;
    while (provedParent[root] != root)
      root = provedParent[root];
    while (provedParent[id] != id) {
      unsigned parent = provedParent[id];
      provedParent[id] = root;
      id = parent;
    }
    return root;
  };
  for (uint64_t key : orderedCandidates) {
    if (shouldStop())
      break;
    ++result.processedPairs;
    const unsigned lhsGraphId = static_cast<unsigned>(key >> 32);
    const unsigned rhsGraphId = static_cast<unsigned>(key);
    if (options.pruneTransitivelyImpliedPairs &&
        lhsGraphId < provedParent.size() &&
        rhsGraphId < provedParent.size() &&
        findProvedRoot(lhsGraphId) == findProvedRoot(rhsGraphId)) {
      ++result.transitivelyProvedPairs;
      continue;
    }
    PairEvaluation evaluation = evaluatePair(lhsGraphId, rhsGraphId);
    evaluation = retryUnknownPair(std::move(evaluation), nullptr, nullptr);
    OfflineSemanticProofPair &pair = evaluation.pair;
    if (evaluation.counterexampleRefuted)
      ++result.counterexampleRefutedPairs;

    switch (pair.status) {
    case SemanticProofStatus::Proved:
      ++result.provedPairs;
      if (options.pruneTransitivelyImpliedPairs &&
          pair.lhsGraphId < provedParent.size() &&
          pair.rhsGraphId < provedParent.size()) {
        unsigned lhsRoot = findProvedRoot(pair.lhsGraphId);
        unsigned rhsRoot = findProvedRoot(pair.rhsGraphId);
        if (lhsRoot != rhsRoot)
          provedParent[rhsRoot] = lhsRoot;
      }
      break;
    case SemanticProofStatus::Refuted:
      ++result.refutedPairs;
      break;
    case SemanticProofStatus::Unknown:
      ++result.unknownPairs;
      break;
    }
    if (pair.status != SemanticProofStatus::Refuted ||
        options.retainRefutedPairs) {
      retainGraphKeys(pair);
      result.pairs.push_back(std::move(pair));
    }
  }
  return result;
}
