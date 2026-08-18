# Compaction Task Cleanup and Replan Under a Fresh Plan ID

## Document Information

- Date: 2026-08-16
- Status: Implemented (PR #52277)
- Language: English (canonical)
- Components: DataCoord / DataNode
- Primary scope:
  - `internal/datacoord/compaction_inspector.go`
  - `internal/datacoord/compaction_task{,_mix,_l0,_clustering,_bump_schema_version}.go`
  - `internal/datacoord/task/global_scheduler.go`
  - `internal/datacoord/garbage_collector.go`
  - `internal/datanode/compactor/executor.go`
  - `pkg/proto/data_coord.proto`
- Related:
  - Issue: [#52332](https://github.com/milvus-io/milvus/issues/52332)
  - [Collection level autocompaction switch](./20230511-collection_level_autocompaction_switch.md)

---

## 1. Summary

A compaction task owes its input segments exactly one thing when it terminates:
the **segment lock** (`SegmentInfo.isCompacting`). `canTriggerSortCompaction`
requires `!isCompacting`, and a flushed segment is published as
`Flushed + IsInvisible` whose only exit is a sorted replacement being committed.
So an input whose cleanup never runs is never re-sorted, and a segment that is
never re-sorted never leaves the growing query path.

This design does two things:

1. Makes cleanup reach **every** terminated task, by giving a task's state a
   single owner and taking the cleanup decision from an immutable snapshot.
2. Replaces every retry path with **one** mechanism: an attempt that ends
   without succeeding is rebuilt at cleanup under a **fresh plan ID and a fresh
   pre-allocated output segment range**, keeping the trigger ID.

The second requires a new persisted state, `CompactionTaskState.retrying`, so
that "this attempt is over but the work is still owed" is a fact on disk rather
than something re-derived later.

---

## 2. Background

### 2.1 Two owners of one task

A compaction task was driven by two independent components:

- **`compactionInspector`** — business logic: `Process()` advances the state
  machine, and cleanup settles what a terminated task owes.
- **`task.GlobalScheduler`** — dispatch: `CreateTaskOnWorker`,
  `QueryTaskOnWorker`, `DropTaskOnWorker`, all of which mutate the same task
  state from worker callbacks.

Both mutated the state with no handover. The callbacks took a *read* lock, which
never serialized two callbacks for the same task. Consequences observed:

- The cleanup decision was re-read after `Process` returned, with the lock
  released in between. A worker callback that fails to probe its node rewrites a
  terminal state back to `pipelining`; a task caught in that window left
  `executingTasks` without ever entering `cleaningTasks` — never cleaned, its
  inputs locked until DataCoord restarted.
- Recovery dropped a task it could not admit. Admission rejects a task whose
  inputs a snapshot protects — exactly the state that terminates a sort task — so
  the record vanished while its inputs stayed locked.
- `resetSegmentCompacting` ran twice for mix and L0, which can unlock segments a
  different compaction has legitimately re-acquired.

### 2.2 Retry was unsafe

`dataCoord.requestTimeoutSeconds` was 600s. Every call it bounds — `createTask`,
`queryTask`, `dropTask`, `QuerySlot` — is a control-plane operation a healthy
node answers in microseconds, and the scheduler waits on all of them per round,
so one black-holed DataNode stalled dispatch for ten minutes.

Shortening it makes failure common, and the pre-existing retry re-dispatched the
task **under the same plan ID and the same pre-allocated output segment IDs**.
That is not survivable when the worker may still be running the plan:

- clustering keys its partition-stats object by plan ID;
- a text index lands on fixed names under the output segment's base path.

A second execution overwrites artifacts the adopted result references, which
neither manifest versioning nor GC can undo.

---

## 3. Design

### 3.1 Single ownership

`task.GlobalScheduler` becomes the sole owner of a task's state.

- Worker callbacks hold the scheduler's per-task lock **exclusively**.
- `Finalize(taskID, fn)` removes the task from dispatch first — so no further
  plan can be handed to a worker — then runs `fn` under that same lock, waiting
  for any in-flight callback to drain. Cleanup runs inside `Finalize`.
- `TryUpdate(taskID, fn)` lets `Process` borrow the lock without waiting behind
  a worker RPC.
- Worker callbacks bail out on any terminal state at entry, before any RPC or
  segment mutation.
- The cleanup decision comes from immutable snapshots taken around `Process`,
  for every compaction type.

Cleanup itself runs **off** the scheduling loop with a bounded fan-out —
membership in the in-flight set (guarded by the same lock as `cleaningTasks`)
is the cleanup slot, so one check deduplicates dispatch and caps concurrency —
while
`cleaningTasks` keeps excluding the task's channel and label from scheduling.
Anything slow that is not cleanup — the worker-side plan drop, the analyze abort
— runs on its own goroutine after cleanup has released its slot, so an
unresponsive DataNode cannot pin a cleanup slot or a channel exclusion.

### 3.2 States

```
pipelining → executing → meta_saved → completed → cleaned
                      ↘ retrying / failed / timeout → cleaned
```

`retrying` (proto value 11) means: **this attempt ended without succeeding and
the work is owed a rebuild under a fresh plan ID.** It is terminal for the
attempt, not for the trigger.

`setAttemptEnded()` is the single place that ends an attempt. It decides there
and then:

- `retrying` while `dataCoord.compaction.maxAttempts` still leaves a rebuild;
- `failed` once it does not.

Deciding at the moment of failure rather than re-deriving it later is what keeps
the answer stable: `maxAttempts` is refreshable, so a cap lowered mid-flight must
not retroactively turn a task already queued for a rebuild into a settled
failure.

Two predicates read the state and nothing else:

- `compactionTaskOwedRebuild(task)` — `state == retrying`, and nothing else.
  Used by cleanup **and** by `summaryCompactionState`, so the two cannot
  disagree. It reads no configuration: the cap was already spent by
  `setAttemptEnded` when it wrote the state, and re-deriving the decision from a
  refreshable parameter is exactly what this state exists to avoid.
- `compactionTaskNeedsCleanup(state)` — terminal and not yet `cleaned`.

`GetCompactionState` counts a task owing a rebuild as running. Before this, a
trigger reported `Completed` the moment its task terminated — before cleanup,
before the replan — while the caller's trigger ID was about to be reused by the
rebuild.

For the global scheduler, `retrying` maps to `taskcommon.Failed`: the scheduler
owes the task nothing further. The inspector, not the scheduler, does the
rebuild.

### 3.3 Replan under a fresh plan ID

At cleanup, a task owing a rebuild is rebuilt as a new record that:

- keeps `TriggerID` (what `ManualCompaction` handed the client and what
  `GetCompactionState` looks up);
- takes a **fresh `PlanID`** and a **fresh, disjoint `PreAllocatedSegmentIDs`
  range of the same size** — the count is the only thing that matters, and the
  old range already carries it, so no per-type sizing rule is reproduced;
- clears `ResultSegments` / `TmpSegments` — results belong to the attempt that
  produced them;
- increments `RetryTimes`;
- for clustering, allocates a **new analyze task ID** and resets
  `AnalyzeVersion`, so the analysis re-runs.

Whatever a zombie worker still writes under the old IDs is unreferenced and
reclaimed by GC.

Carrying the old analyze task over would save a k-means pass, but it would make
the old record's cleanup conditional on the rebuild succeeding — cleanup would
have to be told to leave the analyze record alone *before* the replacement is
known to exist, and every way the rebuild can fail would then strand that record
and its files. Re-running the analysis costs a rare clustering retry some time;
getting the ownership handoff wrong leaks forever, on the paths hardest to test.

### 3.4 The debt must be durable at every instant

`Clean()` overwrites the state with `cleaned`, which is the old record's last
claim that the work is owed. Everything that can fail therefore happens **before**
the clean:

| Step | Where | Can fail |
|---|---|---|
| queue-capacity check | `buildReplacement` | no side effect |
| `AllocID`, `AllocN`, analyze `AllocID` | `buildReplacement` | leaks IDs only |
| `AllocTimestamp` | `buildReplacement` | leaks IDs only |
| **write the replacement record** | `buildReplacement` | nothing persisted |
| `Clean()` the old record | `Finalize` | replacement is erased, round retried |
| admit inputs (`CheckAndSetSegmentsCompacting`) | `enqueueReplacement` | in-memory |
| push onto the queue | `enqueueReplacement` | in-memory |

So the debt is recorded at every instant: first on the old record, then on both,
then only on the new one. After the clean nothing touches the metastore, so
nothing there can lose it.

The replan path deliberately does **not** route through `enqueueCompaction`:
that would re-persist the record, i.e. add a metastore write on the one path
where a failure has nowhere to put the debt back.

Failure handling after the clean:

- **Admission rejected** (conflict / inputs gone / inputs protected): another
  task owns the work, or it cannot be done — erase the record.
- **Queue push lost the race for the last slot**: keep the record. It is the
  only remaining claim on the work, it reports `executing` (truthful), and
  `loadMeta` resubmits it on the next start. The inputs are released so the
  periodic trigger can pick them up meanwhile; whichever gets there first, the
  loser is erased on the conflict.
- **The clean itself failed**: erase the replacement just written. The old
  record still says the work is owed, so the next round builds another one —
  without this, a cleanup stuck on something of its own (clustering drops
  partition stats from object storage, which can fail while the metastore is
  fine) would leave one record per round.

**Recovery rule.** A crash between the write and the clean leaves both records.
Admitting the replacement then would let the old attempt's cleanup release inputs
the new one is already compacting, and a third task could be planned on top of
it. `loadMeta` therefore erases a non-terminal record whose inputs another record
still owes a cleanup for, and lets that cleanup write a fresh replacement. The
pair has exactly one cause: admission makes inputs exclusive, and a terminated
task keeps holding its inputs until cleanup hands them back — every `doClean`
writes `cleaned` before `resetSegmentCompacting`, so a record that is still
cleanup-bound still holds its inputs.

### 3.5 When to stop

- **Attempt cap**: `dataCoord.compaction.maxAttempts` (default 10, refreshable).
  Enforced where the attempt ends (`setAttemptEnded`), not where it is rebuilt.
  Past it the work is left to the periodic trigger.
- **Giving up on a worker**: one rule for every RPC round, identical to the
  create path — **a round that ends without an answer ends the attempt**. The
  query already spent `dataCoord.requestTimeoutSeconds` (30s) on an operation a
  healthy worker answers in microseconds; abandoning is cheap by design (the
  replan cannot collide with whatever the worker is still doing) and the
  attempt cap bounds the churn. No counter, no clock, no per-type variation.
  `ErrNodeNotFound` is the same outcome with a better log line: a DataNode
  deregisters before tearing down its running compactions, so waiting learns
  nothing.
- The assignment is **persisted before** the create RPC; only
  `ErrDuplicatedCompactionTask` — proof the first attempt was accepted — keeps
  it.

### 3.6 Worker-side plan entries

The DataNode executor holds a finished plan's entry — its result binlog lists and
its compactor's plan — until something reclaims it. Two layers:

- **Best-effort release**, sent once from cleanup's single call site, never
  retried and never special-cased: the plan's executor entry, plus (for a
  clustering attempt that failed while analyzing) its analyze job, which would
  otherwise keep a worker slot with nothing left to claim its result. Recovery
  sends none — re-sending would be a retry.
- **A TTL sweep** on the DataNode reclaims terminal entries nothing collected
  within `terminalTaskTTL` (24h, swept every `terminalTaskSweepInterval` = 10m).
  This bounds every path the drop can miss: a node briefly unreachable, a drop
  that outran its own create RPC, a record DataCoord erased without sending one.
  It never touches an executing entry.
- A drop that arrives while the plan is still executing is remembered and applied
  at completion, instead of being reported as success and ignored.

### 3.7 Reclaiming partition-stats objects

`recycleUnusedPartitionStatsFiles` is added to GC. It is the only reclaim path
these objects have: the binlog orphan scan resolves a segment ID out of the path
and this layout (`{root}/part_stats/{collectionID}/{partitionID}/{vchannel}/{version}`)
carries none, and `cleanPartitionStats` only walks versions that reached meta —
a `PartitionStatsInfo` is persisted on completion only, so an abandoned attempt
leaves an object no metadata ever referenced.

A version is garbage when neither a `PartitionStatsInfo` record nor any segment's
`PartitionStatsVersion` names it, and the object is past `missingTolerance`. Both
sources are required: a segment can outlive the record that produced it, and the
delegator prunes with what the segment says.

---

## 4. Invariants

1. `isCompacting` is released exactly once per task, last, inside `doClean`.
2. A task that is terminal and not `cleaned` still holds its input segments.
3. Two live tasks never share an input segment (admission enforces it).
4. A rebuild never reuses a plan ID or an output segment range, so an attempt
   that is still running somewhere cannot collide with the attempt that
   replaced it.
5. At every instant, at least one persisted record claims work that is owed.
6. `RetryTimes` is written only by the replan.
7. A trigger reports `Completed` only when no record under it owes a rebuild.
8. `retrying` never crosses the wire.

---

## 5. Configuration

| Key | Before | After | Notes |
|---|---|---|---|
| `dataCoord.compaction.maxAttempts` | — | `10` | new, refreshable |
| `dataCoord.requestTimeoutSeconds` | `600` | `30` | not exported in `milvus.yaml`, so no existing configuration is affected |
| `dataCoord.sortCompaction.enable` | hidden (`Export: false`, `Forbidden`) | exported, refreshable, default `true` | gates only the creation of new sort debt; owed segments still drain |

`dataCoord.enableCompaction` now gates only the **producers** of new work: the
triggers are not started and `ManualCompaction` is rejected while it is off. The
inspector itself always runs, because whatever reaches its queue is either
inherited debt (recovered tasks and their replans) or work correctness requires
regardless of the switch — an import's sort compaction, without which imported
segments never leave `IsInvisible`. Gating execution froze those tasks in the
queue holding their segment locks until restart.

Sort triggering no longer depends on `dataCoord.compaction.enableAutoCompaction`
for the same reason. The merge half of `singleCompactionPolicy` still honors it.

`dataCoord.sortCompaction.enable` becomes a real, exported, runtime-refreshable
switch (it was `Export: false, Forbidden: true` — undocumented and frozen), and
it follows the same producer/drain rule as `enableCompaction`: **the switch is
read only where sort debt is created, never where it is drained.**

- **Producers (read the switch):** flush publishing a segment as
  `Flushed+IsInvisible` (`flushFlushingSegment`, segment-creation RPC), and
  import planning preallocating sorted segment IDs.
- **Drains (read the debt, not the switch):** whenever the policy runs at all
  — either of its halves enabled — the sweep sorts segments already published
  invisible regardless of the sort switch; only re-sorting *visible* unsorted
  segments is declined while it is off. With both halves off the policy idles
  and owed segments wait, still served from the growing path — the same state
  `dataCoord.enableCompaction=false` produces — and re-enabling either half
  resumes the drain. The import checker decides per job from the plan (sorted IDs
  preallocated ⇒ the sort stage runs, switch or no switch); progress reporting
  reads the same plan. The index inspector waits for the sort of any segment
  published invisible instead of indexing the unsorted original.

Reading the live switch on the drain side broke both toggle directions:
off mid-import completed jobs on origin segments that were published invisible
(data never served), and on mid-import indexed positionally into sorted segment
IDs that were never allocated (out-of-range panic in `checkSortingJob`).

---

## 6. Compatibility

- **Upgrade.** Nothing writes `timeout` any more — every worker-reported
  timeout goes through `setAttemptEnded` — so a persisted `timeout` can only
  predate this change. It is treated as settled: cleanup still runs and still
  releases its inputs, and the periodic trigger picks the work up again. That is
  what the old code did with the same record, so the upgrade neither regresses
  it nor retroactively improves it.
- **Mixed version.** Unaffected. `CompactionTaskState` crosses the wire only in
  `CompactionPlanResult.state`, which DataNode fills and never sets to
  `retrying`.
- **Downgrade is not handled.** An older DataCoord's `Process` has no branch for
  `retrying`, so a record left in that state across a downgrade would sit there
  holding its inputs. The exposure is the seconds between an attempt ending and
  cleanup writing `cleaned`.

---

## 7. Alternatives considered

- **Re-dispatch under the same plan ID.** Rejected: collides with a worker that
  may still be running the plan, on artifacts named after the plan ID and the
  output segment range (§2.2).
- **Keep clustering's in-place retry loop.** Rejected: it was a second retry
  mechanism with different rules, and it reset `RetryTimes` on every forward
  state transition, so no cap could read the field.
- **Derive "owes a rebuild" instead of persisting it.** Rejected: `maxAttempts`
  is refreshable, so the derived answer can change under a task that cleanup has
  already committed to rebuilding.
- **Hand the input claim over to the replacement instead of releasing and
  re-claiming it.** Rejected: it requires the replacement to be live before the
  old attempt is cleaned, and an in-flight callback of the old attempt could
  then mutate the inputs while the new attempt is compacting them.
- **Applying the attempt cap to legacy `timeout` records at read time**, so
  that a `timeout` with retries left is also rebuilt. Rejected: it puts a
  refreshable parameter back in the predicate that cleanup and the trigger
  summary both read, which is the instability `retrying` exists to remove, and
  the two could then disagree across a configuration refresh. A legacy record is
  settled instead — the same reading the code that wrote it had.
- **A time budget, and then a consecutive-unanswered-rounds counter, for giving
  up on a worker.** Both rejected for the same reason, the counter last: each is
  a second give-up mechanism layered on rounds that are already time-bounded
  (30s each) and attempt-capped, buying only tolerance for a worker that is
  reachable enough to hold a session yet silent for a full RPC round — a state
  with no legitimate cause. One rule remains: an unanswered round ends the
  attempt, on the query path exactly as on the create path.
- **A runtime reconcile loop for records that are persisted but unqueued.**
  Rejected: `loadMeta` already resubmits them, and the pre-check that makes the
  situation reachable only through a lost race is cheaper than a loop.

---

## 8. Test plan

- Cleanup decision from snapshots, for every compaction type; `Finalize` /
  `TryUpdate` ownership under the scheduler lock; terminal-state entry guards;
  single release of `isCompacting`.
- Recovery: deferring cleanup off the readiness path; releasing inputs it cannot
  queue; failing startup on an unwritable metastore; erasing a replacement whose
  predecessor is not cleaned yet.
- Replan: fresh-ID invariants (same input set, disjoint output range, preserved
  trigger ID) on every failure class; the record is durable before the clean; a
  clean that fails takes the replacement back; a replan that loses its inputs
  erases its own record; a replan that loses the last queue slot keeps it.
- The cap: a settled failure is not rebuilt; a trigger keeps reporting executing
  while a rebuild is owed.
- Consecutive-silence give-up with reset-on-answer; duplicate-create keeping the
  assignment.
- DataNode: the TTL sweep and its executing-entry exclusion; deferred drop.
- GC: both halves of the partition-stats reference check, the grace period, and
  the path parser's rejections.
- Metrics: every bucket of `datacoord_compaction_task_num` returns to where it
  started once a task's lifecycle completes, including a task that never reaches
  a worker.
