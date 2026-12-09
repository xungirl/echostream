/**
 * Content of the "Under the hood" section. Every number here is copied from results/ (see README
 * "Project Journey" and BENCHMARK.md); function names are the real ones in the repo.
 */

export type Lane = "read" | "write" | "release";

export interface ArchNode {
  id: string;
  lane: Lane;
  x: number;
  y: number;
  title: string;
  code: string;
  desc: string;
  tip: string;
  /** re-implemented in TypeScript and running on this page */
  inTab?: boolean;
}

export const NODE_W = 160;
export const NODE_H = 104;
const RY = 78;
const WY = 356;
const col = (i: number) => 36 + i * 188;

export const NODES: ArchNode[] = [
  {
    id: "api", lane: "read", x: col(0), y: RY,
    title: "API × 4", code: "GET /recommend", desc: "nginx → stateless replicas",
    tip: "Every request gets a 250 ms budget. A stage that runs out of time is labeled as degraded in the response instead of failing it. 200 requests/s: p50 12.1 ms, p99 26.3 ms.",
  },
  {
    id: "ann", lane: "read", x: col(1), y: RY, inTab: true,
    title: "Two-tower + ANN", code: "ShardClient.search()", desc: "4 shards × 2 replicas",
    tip: "A two-tower net trained with in-batch softmax and logQ correction: NDCG@10 0.043 → 0.080 (0.007 without logQ). The vector search fans out to 4 shards with per-attempt timeouts, replica failover and outlier ejection; a missing shard gives a partial result, not an error.",
  },
  {
    id: "merge", lane: "read", x: col(2), y: RY, inTab: true,
    title: "Merge 5 recall paths", code: "merge_with_quotas()", desc: "≈ 200 candidates, deduped",
    tip: "Two-tower, ItemCF, 7-day trending, platform popularity and caption-based cold start each propose up to 200 videos. Every candidate remembers which paths proposed it: those are the colored badges on the cards above.",
  },
  {
    id: "feat", lane: "read", x: col(3), y: RY, inTab: true,
    title: "Real-time features", code: "FeatureStore.get()", desc: "3 Redis nodes, by user",
    tip: "Your latest reactions and counters, sharded by user with consistent hashing. When a node is frozen, the third of users it owns get a labeled feature_store_unavailable response (33–37% of responses in the chaos runs), and nobody gets an error.",
  },
  {
    id: "rank", lane: "read", x: col(4), y: RY, inTab: true,
    title: "Rank", code: "LightGBM ranker", desc: "40 features · AUC 0.861",
    tip: "One feature builder shared by training and serving, so offline and online agree. Recall + rank: NDCG@10 0.110, +0.030 over recall alone. The first version of this ranker lost to no ranker at all (Stage 4 below).",
  },
  {
    id: "mmr", lane: "read", x: col(5), y: RY, inTab: true,
    title: "Re-rank", code: "mmr_rerank(λ = 0.7)", desc: "diversity 0.746 → 0.896",
    tip: "Maximal Marginal Relevance trades a little relevance for variety. λ was chosen by a rule written before the sweep: NDCG@10 0.1100 → 0.1099 (not significant) while category diversity rose from 0.746 to 0.896.",
  },
  {
    id: "swipe", lane: "write", x: col(0), y: WY,
    title: "Swipe event", code: "POST /events", desc: "watch · skip · like + event id",
    tip: "Each reaction is an event with a unique id, so a retried send can never be counted twice.",
  },
  {
    id: "streams", lane: "write", x: col(1), y: WY,
    title: "Redis Streams × 8", code: "stream_for_user()", desc: "partitioned by user",
    tip: "Partitioning by user keeps each user's events in order. Each partition has exactly one owner at a time (a lease); a plain consumer group would interleave one user's events across workers.",
  },
  {
    id: "worker", lane: "write", x: col(2), y: WY,
    title: "Go workers × 4", code: "Worker.Run()", desc: "leases · XAUTOCLAIM · DLQ",
    tip: "Ported from Python to Go line for line: 2.0× end-to-end throughput, 5.9× less CPU, identical output (14,802 feature keys, 28 dead letters). kill -9 mid-batch, three times: pending events taken over with XAUTOCLAIM, 0 of 7,176 users wrong.",
  },
  {
    id: "lua", lane: "write", x: col(3), y: WY,
    title: "Atomic apply", code: "apply_event.lua", desc: "dedupe + update, one step",
    tip: "A Lua script on the user's feature node checks the event id and applies the event atomically: an exactly-once effect over at-least-once delivery. Replaying all 12,530,806 KuaiRec events: 0 duplicates, 0 counter mismatches.",
  },
  {
    id: "gate", lane: "release", x: 822, y: WY,
    title: "Train + eval gate", code: "regression_gate()", desc: "paired bootstrap CIs",
    tip: "Every new model is compared with the live one before release. 5 planted regressions + 3 harmless changes: 4 caught, 1 missed, 1 false alarm (recall 0.8, precision 0.8).",
  },
  {
    id: "canary", lane: "release", x: 1004, y: WY,
    title: "Shadow → canary", code: "RolloutController", desc: "10% of users, auto-rollback",
    tip: "A new model first scores traffic in the shadow, then serves 10% of users. A deliberately slow ranker (p99 207–427 ms) degraded 185 of 312 canary responses and was rolled back automatically in about a second.",
  },
];

export const byId = Object.fromEntries(NODES.map((n) => [n.id, n])) as Record<string, ArchNode>;

/** Order of the glowing highlight: one request, then one swipe that changes the next request. */
export const TOUR = ["api", "ann", "merge", "feat", "rank", "mmr", "out", "swipe", "streams", "worker", "lua", "feat"];

export const STATS = [
  { value: 18.5, format: (v: number) => `${v.toFixed(1)}k`, label: "lines of code", sub: "Python · Go · TypeScript · Lua" },
  { value: 192, format: (v: number) => Math.round(v).toString(), label: "automated tests", sub: "pytest 126 · vitest 45 · go test 21" },
  { value: 13, format: (v: number) => Math.round(v).toString(), label: "build stages", sub: "each measured before the next" },
  { value: 12.53, format: (v: number) => `${v.toFixed(2)}M`, label: "real events replayed", sub: "0 of 7,176 users mismatched" },
];

export interface Stage {
  n: string;
  title: string;
  built: string;
  broke?: string;
  status: "done" | "current" | "todo";
}

export const JOURNEY: Stage[] = [
  { n: "Stage 0", status: "done", title: "Data & labels",
    built: "12.5M KuaiRec interactions, checksummed; “liked” defined as watching more than twice through.",
    broke: "86.3% of the test window’s positives were videos missing from training. Models are refit before test; tuning stays on validation." },
  { n: "Stage 1", status: "done", title: "Leak-free evaluation + baselines",
    built: "Time-based split, Recall/NDCG with bootstrap confidence intervals, popularity · ItemCF · ALS.",
    broke: "The “best” baseline flips with the evaluation: popularity wins on the log, ItemCF on the fully observed matrix. Both are kept." },
  { n: "Stage 2", status: "done", title: "Two-tower retrieval + vector search",
    built: "NDCG@10 0.043 → 0.080. Without the logQ correction: 0.007.",
    broke: "faiss, PyTorch, LightGBM and implicit each bundle their own OpenMP; PyTorch plus any of the others in one process crashed. Training moved to subprocesses." },
  { n: "Stage 3", status: "done", title: "Multi-path recall + cold start",
    built: "Five recall paths merged with quotas; caption embeddings for brand-new videos.",
    broke: "Quotas tuned on validation made test recall worse than the two-tower alone (0.233 vs 0.271). Reported, not re-tuned on test." },
  { n: "Stage 4", status: "done", title: "LightGBM ranking",
    built: "40 features shared by training and serving. NDCG@10 0.110.",
    broke: "Version 1 lost to no ranker (0.070 vs 0.080): a feature was three weeks staler in training than in serving. Fixed the training protocol; both runs kept." },
  { n: "Stage 5", status: "done", title: "Distributed serving + chaos tests",
    built: "Sharded vector index, scatter-gather with deadlines, partitioned streams, sharded feature store, a 400-line process supervisor.",
    broke: "A worker started while Redis was still loading died silently and sat idle. Added startup retries and crash-exit so the supervisor restarts it." },
  { n: "Stage 6", status: "done", title: "MMR diversity re-ranking",
    built: "Category diversity 0.746 → 0.896 at no measurable cost in relevance.",
    broke: "Wrote the rule for picking λ before running the sweep, so the result could not be cherry-picked." },
  { n: "Stage 7", status: "done", title: "Pre-registered simulated A/B test",
    built: "Hypotheses committed before the run; 1,411 fully observed users, 5 screens each.",
    broke: "The ranker that won offline lost online (offline vs online order: Kendall τ = −0.4). Pre-registered, so the result stands." },
  { n: "Stage 8", status: "done", title: "Postgres, caching, safe rollout",
    built: "Shadow → canary → promote or automatic rollback; 200 concurrent cache misses → 1 computation.",
    broke: "The cache cut p50 from 10.3 to 3.1 ms but made p99 worse (21 → 81 ms). Kept on the page as found." },
  { n: "Stage 9", status: "done", title: "Release-guard agent",
    built: "A regression gate plus a hand-written tool loop that investigates a blocked model and writes an incident report.",
    broke: "The agent named the right root cause for 2 of 4 blocked models. The misses and why are in the report." },
  { n: "Stage 10", status: "done", title: "Operator dashboard",
    built: "Live feed, per-shard latency waterfall, and kill / freeze / slow buttons on every process.",
    broke: "With a shard slowed on both replicas and a feature node frozen, the page still renders and says exactly what degraded." },
  { n: "Stage 11", status: "done", title: "Benchmarks, interview notes, drills",
    built: "Every number traced to one of 63 result files, with the exact command that produced it." },
  { n: "Stage 12", status: "done", title: "Event worker rewritten in Go",
    built: "2.0× throughput, 5.9× less CPU, byte-identical output to the Python worker.",
    broke: "Matching the two implementations exposed two poison-message crashes in the Python worker; both fixed." },
  { n: "Stage 13", status: "current", title: "This page",
    built: "The read path re-written in TypeScript on an int8 model bundle (10 MB). 300 of 300 screens identical to Python." },
  { n: "Next", status: "todo", title: "E-commerce domain",
    built: "Same system on Amazon Reviews 2023 through the domain adapter." },
];
