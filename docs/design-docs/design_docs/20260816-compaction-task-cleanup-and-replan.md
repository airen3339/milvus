# Compaction Task Cleanup and Replan Under a Fresh Plan ID

## Document Information

- Date: 2026-08-16
- Status: Proposed (PR #52277)
- Language: English (canonical)
- Components: DataCoord / DataNode
- Primary scope:
  - `internal/datacoord/compaction_inspector.go`
  - `internal/datacoord/compaction_task{,_mix,_l0,_clustering,_bump_schema_version}.go`
  - `internal/datacoord/compaction_task_meta.go`
  - `internal/datacoord/task/global_scheduler.go`
  - `internal/datacoord/garbage_collector.go`
  - `internal/datanode/compactor/executor.go`
  - `pkg/proto/data_coord.proto`
  - `pkg/util/paramtable/component_param.go`
  - `internal/datacoord/copy_segment_{task,inspector}.go` (§3.8)
  - `internal/datanode/importv2/task_manager.go`
- Changed by the same PR but not designed here: the external-collection-refresh
  task path. It adopts this document's "an unanswered RPC round ends the
  attempt" rule and independently arrives at a fresh-identity replacement of its
  own; its attempt accounting is not analyzed here.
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
- A **terminal-state worker drop is sent after the lock is released**, never
  inside it (§3.6). It is the one worker RPC that is not the callback's own
  business, and `Finalize` is the thing that would queue behind it.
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
— runs on its own goroutine after cleanup has released its slot. Together with
the rule that the scheduler's own drops are sent outside the per-task lock
(§3.6), this is what keeps an unresponsive DataNode from pinning a cleanup slot
or a channel exclusion: no path holds either behind a worker RPC.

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
| `Clean()` the old record | `Finalize` | both records remain, round retried |
| admit inputs (`CheckAndSetSegmentsCompacting`) | reconciler | in-memory |
| push onto the queue | reconciler | in-memory |

So the debt is recorded at every instant: first on the old record, then on both,
then only on the new one. After the clean nothing touches the metastore, so
nothing there can lose it.

The replan path deliberately does **not** route through `enqueueCompaction`:
that would re-persist the record, i.e. add a metastore write on the one path
where a failure has nowhere to put the debt back.

**Normal producer handoff.** `enqueueCompaction` reserves queue capacity after
claiming the inputs and before allocating the timestamp or persisting the task.
Reservations count toward the queue limit, so concurrent producers cannot both
observe the last slot as available. A failure before persistence releases both
the reservation and the input claim; after persistence, publishing into the
reserved slot cannot return queue-full. This removes the persist→enqueue gap in
which a durable `pipelining` record previously had no runtime owner.

**Driving the replacement: a stateless reconciler.** After the clean, the
replacement is a persisted `pipelining` record that no queue holds. One sweep on
the schedule loop (`reconcileReplacements`, every `scheduleInterval`) drives
every such record to one of its two terminal ownership states — queued, or
erased — re-deriving everything from persisted meta each round. There is no
in-memory ownership state: a record the round cannot finish is simply found
again on the next one, and after a restart the same sweep resumes from the same
persisted facts. Steady-state retry and crash recovery are one code path.

The sweep's scope is exact without any new persisted field:
`state == pipelining && RetryTimes > 0` and not present in the queue or
`executingTasks`. `enqueueCompaction` claims, persists, and queues in one call
— so the replan path is the only writer that persists a record before it is
queued — and the replan is `RetryTimes`' only writer. A record a concurrent
`enqueueCompaction` is mid-flight with is therefore never touched.

Each candidate is decided by predicates over the same scan, in order:

1. **Inputs overlap a record that still owes cleanup** (terminal, not
   `cleaned`): the predecessor still holds them — its clean releases them last —
   so admission can only conflict. Wait.
2. **Inputs overlap any other live record** (non-terminal, not an unowned
   replan): a VISIBLE winner claimed the work after cleanup released the inputs.
   The lost-race rule applies — whichever got there first owns the work — and
   the loser's record is erased. A failed erase costs nothing: the next round
   re-derives the same verdict and retries the same drop.
3. **Queue full**: wait, without claiming and releasing the inputs.
4. **Admit and queue.** A bare admission conflict with no winner visible in
   meta is NOT decisive: it is either the predecessor's clean between its
   durable cleaned-write and its in-memory flag release, or a concurrent
   `enqueueCompaction` that claimed the inputs but has not persisted its record
   yet. Both resolve within a round — the flags get released, or the winner's
   record becomes visible and rule 2 erases. Erasing on the conflict alone
   would lose the work whenever the invisible claimant subsequently fails its
   own enqueue and releases everything. The remaining admission errors (inputs
   gone, snapshot-protected, unbuildable) are decisive and erase the record.
5. **Queue push lost the last-slot race**: release the claim; the record
   retries next round.

Two consequences of deriving from meta rather than remembering:

- **`cleaned` and absent are the same fact.** Cleaned records are GC'd on a
  timer measured from `StartTime`, so any predicate keying on "the predecessor
  record exists" would flip when GC runs. Rules 1–2 therefore key only on
  states that still hold inputs (`needs-cleanup`) or still claim work
  (non-terminal); a `cleaned` or missing predecessor reads identically as
  "released".
- **A clean that fails leaves both records, and the next cleanup round must
  reuse the same replacement.** `replacementForCleanup` finds it in meta by
  input-set overlap with the predecessor — unique, because admission keeps
  live input sets exclusive and a terminated task holds its inputs until its
  clean. Erasing and rebuilding instead has an unrecoverable double-failure
  window: if the erase fails, the next round persists a second replacement
  over the first.

**Recovery rule.** A crash between the write and the clean leaves both records.
Admitting the replacement then would let the old attempt's cleanup release inputs
the new one is already compacting, and a third task could be planned on top of
it. `loadMeta` therefore **defers** a non-terminal record whose inputs another
record still owes a cleanup for: the record is left exactly as it is, neither
submitted nor claiming inputs — the predecessor's reconstructed claim covers
them — and the runtime pair (cleanup reuses it, the reconciler admits it) picks
it up as if the crash had not happened. The pair has exactly one cause:
admission makes inputs exclusive, and a terminated task keeps holding its inputs
until cleanup hands them back — every `doClean` writes `cleaned` before
`resetSegmentCompacting`, so a record that is still cleanup-bound still holds
its inputs.

Cost. A round first collects the plan IDs some runtime structure already owns —
one walk each over the queue, `executingTasks` and `cleaningTasks` — then makes
one clone-free pass over persisted meta (`compactionTaskMeta.Range`) looking for
candidates. In the steady state, where there is no replan pending, that is where
it stops: nothing is cloned and no admission is attempted. Only a round that
actually finds a candidate pays for the second meta pass that derives which
inputs are held, and for cloning the candidates it will drive.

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

- **Best-effort release**, never retried and never special-cased: the plan's
  executor entry, plus (for a clustering attempt that failed while analyzing)
  its analyze job, which would otherwise keep a worker slot with nothing left to
  claim its result. Recovery sends none — re-sending would be a retry.

  Cleanup is not the only sender. The global scheduler also drops the plan when
  a task reaches a terminal state under its own dispatch — `schedule()` on a
  create that terminated immediately, `check()` on a query that ended the
  attempt — which for a replanned attempt is the ordinary path and runs before
  cleanup. A plan can therefore be dropped more than once, and that is harmless
  by construction: `RemoveTask` is idempotent, a drop for an executing plan is
  remembered and applied at completion, and a drop for an already-reclaimed
  entry is a no-op. Deduplicating them would mean tracking cross-component state
  to save an RPC that costs nothing when it lands twice.

  **Every one of these sends happens outside the per-task lock.** The drop is
  bounded only by `dataCoord.requestTimeoutSeconds`, so sending it inside the
  scheduler's critical section would let a node that stopped answering hold the
  per-task lock for a second full timeout on top of the one its query already
  spent — and `Finalize` waits on exactly that lock, so the stall would land on
  cleanup, holding its slot and channel exclusion for the duration.
  `TryAbortAndRemoveTask`, `schedule()` and `check()` all relinquish ownership
  under the lock and send afterwards.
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

### 3.8 The same rule for copy-segment

Copy-segment (the data mover behind snapshot restore) takes §3.5's "a round that
ends without an answer ends the attempt" rule, and takes §4's fresh-identity
rule with it. A query that produces no answer replans the task as a **new
record**: a fresh task ID, and a fresh target segment ID for every mapping,
carrying the source IDs and the planned row counts and positions over unchanged.

Why the target IDs and not just the task ID: a copy target object key is a pure
function of the target segment ID (`{logType}/{collection}/{partition}/{segment}
/{field}/{logID}`, with only the first three substituted). Re-dispatching under
the same target IDs points two live attempts at identical keys, which is
precisely what nothing downstream can then tell apart. Index output already
rotated per attempt — a fresh buildID on every dispatch — so this closes the
half of the rule binlog output was missing.

- **Ordering.** The replacement is persisted first, every abandoned target is
  then marked `Dropped`, and only then is the record that inventories those
  targets retired. Thus the work is claimed at every instant and a failed
  target-state write cannot turn an `Importing` segment into a permanent leak.
- **Recovery.** A crash or metadata failure during that handoff leaves both
  records claiming the same source segments. `reconcileReplannedTasks` resolves
  the pair by attempt number — source IDs never move across a replan, so they
  identify the contended work — but keeps both tasks out of scheduling until
  every loser target is `Dropped` and the loser record is retired. The periodic
  inspector retries either write. Keeping both runnable would let two tasks copy
  the same sources to different targets and flush both, duplicating restored
  data.
- **No worker drop from the query path.** It runs under the scheduler's per-task
  lock, and the drop is an RPC bounded only by `dataCoord.requestTimeoutSeconds`
  against the node that just failed to answer. Once the replacement is durable,
  an in-process fence reports the superseded attempt as terminal to the
  scheduler while its persisted protobuf remains non-failed for the job checker;
  the scheduler therefore sends the drop after the unlock (§3.6), without
  failing a restore whose handoff cleanup merely needs retrying.
- **No object cleanup on the worker.** The DataNode reclaims only its in-memory
  task record. It deliberately never deletes the objects an attempt wrote:
  before this change those keys were shared with the attempt that replaced it,
  so "cleaning up its own files" could delete a live restore, and DataCoord's GC
  already reclaims them — a failed task drops its targets, and the binlog orphan
  scan removes whatever is left under a segment meta no longer names.
- **Cap.** `dataCoord.copySegmentMaxAttempts` (default 10) bounds the churn;
  past it the job is settled as failed. The count rides on the existing
  `CopySegmentTask.task_version`, so no proto change was needed.

One prerequisite had to be fixed first: a StorageV3 segment abandoned before it
published anything has an empty `ManifestPath`, and `removeDroppedSegmentFiles`
treated that as a parse failure — returning before `DropSegment`, so the meta
entry survived forever, and while it survived the orphan scan kept every object
under it too. Rotating identities turns that from a rare restore-failure case
into a routine one, so it is now handled as what it is: a segment with no
manifest to remove.

---

## 4. Invariants

**The rule these exist to serve, stated once.** *A retry never writes where its
predecessor could still be writing.* An attempt that is abandoned is not
necessarily an attempt that has stopped, so the only safe way to retry is to
give the new attempt an identity — task ID and every output name derived from it
— that the old one cannot possibly produce. Then two attempts cannot collide no
matter what the abandoned worker is still doing, and whatever it writes is
unreferenced and reclaimable. Invariant 4 below is this rule for compaction.

The rule is not compaction-specific and holds for every task type that can be
re-dispatched: compaction satisfies it with a fresh plan ID and a fresh output
segment range, external collection refresh with a fresh task ID, and
copy-segment with a fresh task ID and a fresh set of target segment IDs (§3.8).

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
9. A persisted record with `state == pipelining && RetryTimes > 0` that no
   runtime structure holds is a replan awaiting the reconciler, and nothing
   else can look like one: every other producer claims, persists, and queues in
   one call, and only the replan writes `RetryTimes`.

---

## 5. Configuration

| Key | Before | After | Notes |
|---|---|---|---|
| `dataCoord.compaction.maxAttempts` | — | `10` | new, refreshable |
| `dataCoord.requestTimeoutSeconds` | `600` | `30` | not exported in `milvus.yaml`, so no existing configuration is affected |
| `dataCoord.sortCompaction.enable` | hidden (`Export: false`, `Forbidden`) | exported, still `Forbidden`, default `true` | gates only the creation of new sort debt; owed segments still drain |

`dataCoord.enableCompaction` now gates only the **producers** of new work: the
triggers are not started and `ManualCompaction` is rejected while it is off. The
inspector itself always runs, because whatever reaches its queue is either
inherited debt (recovered tasks and their replans) or work correctness requires
regardless of the switch — an import's sort compaction, without which imported
segments never leave `IsInvisible`. Gating execution froze those tasks in the
queue holding their segment locks until restart.

Sort triggering no longer depends on `dataCoord.compaction.enableAutoCompaction`
for the same reason. The merge half of `singleCompactionPolicy` still honors it.

`dataCoord.sortCompaction.enable` becomes a real, exported switch (it was
`Export: false` — undocumented), and it follows the same producer/drain rule as
`enableCompaction`: **the switch is read only where sort debt is created, never
where it is drained.**

It keeps `Forbidden: true`, but nothing here relies on that flag meaning the
value cannot move. `Forbidden` only makes the config manager drop change
*events* for the key: `Manager.GetConfig` reads runtime overlays and the config
source's own snapshot ahead of any forbidden-key check, and a source replaces
that snapshot (and evicts the typed cache) before it publishes the event it is
about to have ignored. A runtime update therefore still lands. What makes that
harmless is the producer/drain split below plus the fact that **each import job
snapshots the decision into its persisted task plan** when its tasks are
planned; the plan stays authoritative afterwards, across both a toggle and a
restart. Correctness comes from the plan, not from the knob holding still.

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
- **An in-memory ownership state machine for replacements** — a runtime owner
  object per durable replan record, with awaiting-cleanup / ready / dropping
  states, an in-flight latch, and a predecessor index, handed from the cleanup
  goroutine to a retry loop. Rejected after being implemented: every state
  duplicated a fact already derivable from persisted meta (awaiting-cleanup ≡
  inputs overlap a record owing cleanup; ready ≡ they do not; dropping ≡ re-run
  the admission and get the same answer), the handoff invariants — exactly one
  owner per record, owner-identity checks on every transition — had to hold
  across three goroutines, and restart recovery and steady-state retry were two
  code paths maintaining the same guarantee. The reconciler re-derives all
  three states per round, is idempotent by construction, and is the recovery
  path.
- **Relying on `loadMeta` to resubmit a replan that lost the last queue slot.**
  Rejected: it strands the record — and the trigger a `ManualCompaction` caller
  is polling — until a restart happens to occur.
- **Erasing a replan on a bare admission conflict.** Rejected: the conflicting
  claim can be invisible in meta (the predecessor's cleaned-write→flag-release
  window, or an `enqueueCompaction` between its claim and its persist), and
  that claimant can still fail its own enqueue and release everything — erasing
  the loser first would then lose the work. The erase requires a winner visible
  in meta; a bare conflict just waits a round.
- **Queueing the replacement directly from the cleanup goroutine.** Rejected:
  a second driver racing the reconciler for the same records buys one schedule
  round of latency on a path that is already a failure retry, at the price of
  every cross-goroutine dedup concern the ownership machine existed to manage.

- **Mutating copy-segment's task record in place instead of replacing it** —
  keeping the task ID and rewriting only its target segment IDs. Rejected: it
  leaves the DataNode's owner fence, which keys on task ID, unable to tell the
  attempts apart, so a re-dispatch landing on the node that still holds the old
  record is silently cancelled; and it makes an ordinary late response from the
  abandoned attempt indistinguishable from a corrupt one, since the result
  validation also fences by target segment ID. Replacing the record removes both
  problems rather than compensating for them (§3.8).
- **Letting the copy-segment worker delete the objects an abandoned attempt
  wrote.** Rejected: before §3.8 those keys were shared with the attempt that
  replaced it, so the cleanup could delete a live restore; and DataCoord's GC
  already reclaims them once the abandoned targets are dropped. The worker keeps
  the inventory for diagnostics and deletes nothing.

---

## 8. Test plan

- Cleanup decision from snapshots, for every compaction type; `Finalize` /
  `TryUpdate` ownership under the scheduler lock; terminal-state entry guards;
  single release of `isCompacting`.
- Lock discipline: the terminal-state worker drop is sent only after the
  per-task lock is released, on both dispatch paths (create-terminated and
  query-terminated). The test asserts the lock is already free from inside
  `DropTaskOnWorker`, so putting the RPC back under the lock fails it.
- Recovery: deferring cleanup off the readiness path; releasing inputs it cannot
  queue; failing startup on an unwritable metastore; deferring a replacement
  whose predecessor is not cleaned yet and reusing it afterwards.
- Queue admission: two producers contending for the final slot; the first
  reservation prevents the second from persisting, and pre-persistence failures
  release the reservation and input claim.
- Replan: fresh-ID invariants (same input set, disjoint output range, preserved
  trigger ID) on every failure class; the record is durable before the clean; a
  clean that fails reuses the same durable replacement on the next round; a
  replan whose inputs a visible task owns erases its own record, while a bare
  conflict with no visible winner keeps it for the next round; a failed erase
  is retried across rounds; a replan that loses the last queue slot keeps its
  record and is re-queued by a later round.
- The cap: a settled failure is not rebuilt; a trigger keeps reporting executing
  while a rebuild is owed.
- Consecutive-silence give-up with reset-on-answer; duplicate-create keeping the
  assignment.
- DataNode: the TTL sweep and its executing-entry exclusion; deferred drop.
- GC: both halves of the partition-stats reference check, the grace period, and
  the path parser's rejections; a StorageV3 segment with no manifest still
  retires, so neither its meta nor its objects outlive it.
- Copy-segment replan: an unanswered query retires the record and leaves exactly
  one claim on the work, under a new task ID, with target segment IDs that
  differ from the abandoned ones and the planned row counts carried over; the
  abandoned targets end up Dropped; a failed target-state write retains the old
  cleanup record and fences both attempts from scheduling until a later retry;
  the job stays Executing. The attempt cap settles the job instead of rebuilding
  again. The worker sweep reclaims records and deletes no objects — asserted by
  installing no deletion expectation at all, so any object delete fails the
  test.
- Metrics: every bucket of `datacoord_compaction_task_num` returns to where it
  started once a task's lifecycle completes, including a task that never reaches
  a worker.
