// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package datacoord

import (
	"context"
	"fmt"

	"github.com/milvus-io/milvus/internal/datacoord/task"
	"github.com/milvus-io/milvus/pkg/v3/metrics"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
)

type CompactionTask interface {
	task.Task
	// Process performs the task's state machine
	//
	// Returns:
	//   - <bool>:  whether the task state machine ends.
	//
	// Notes:
	//
	//	`end` doesn't mean the task completed, its state may be completed or failed or timeout.
	Process() bool
	// Clean performs clean logic for a fail/timeout task
	Clean() bool
	BuildCompactionRequest() (*datapb.CompactionPlan, error)
	GetSlotUsage() int64
	GetLabel() string

	SetTask(*datapb.CompactionTask)
	GetTask() *datapb.CompactionTask
	ShadowClone(opts ...compactionTaskOpt) *datapb.CompactionTask

	SetNodeID(UniqueID) error
	NeedReAssignNodeID() bool
	SaveTaskMeta() error
}

// replannableTask is the slice of a compaction task abandonAttempt needs. All
// four implementations live in this package, so the unexported saver is
// reachable here.
type replannableTask interface {
	GetTask() *datapb.CompactionTask
	updateAndSaveTaskMeta(opts ...compactionTaskOpt) error
}

// abandonAttempt gives up on an attempt whose outcome could not be established.
// setAttemptEnded decides what that means for the work -- a rebuild under a
// fresh planID, or the trigger's final failure -- so this only has to persist
// the decision along with why the attempt ended.
//
// A failed save is not an error worth propagating: the state stays executing and
// the next round asks again, which is the same thing this call was trying to
// arrange.
func abandonAttempt(t replannableTask, reason string) {
	if err := t.updateAndSaveTaskMeta(
		setAttemptEnded(),
		setFailReason(reason),
	); err != nil {
		mlog.Warn(context.TODO(), "failed to persist abandoned compaction attempt",
			mlog.Int64("planID", t.GetTask().GetPlanID()),
			mlog.String("reason", reason),
			mlog.Err(err))
	}
}

// The two predicates below are derived from one another so the containment
// stays explicit: every state that owes cleanup is terminal, and cleanup is the
// only thing that may follow a terminal state.
//
//	terminal (completed|failed|timeout|retrying|cleaned)
//	  ⊃ needsCleanup (minus cleaned: already cleaned, nothing owed)
//
// Whether cleanup also owes a rebuild is a separate question, answered by
// compactionTaskOwedRebuild above -- it depends on the record, not just on the
// state.

// isTerminalCompactionTaskState reports whether a state ends the task's
// execution. Only cleanup may follow one.
func isTerminalCompactionTaskState(state datapb.CompactionTaskState) bool {
	return state == datapb.CompactionTaskState_completed ||
		state == datapb.CompactionTaskState_failed ||
		state == datapb.CompactionTaskState_timeout ||
		state == datapb.CompactionTaskState_retrying ||
		state == datapb.CompactionTaskState_cleaned
}

// workerCallbackPreempted reports whether a worker callback must return without
// doing anything. Callbacks are serialized by the scheduler's per-task lock (see
// task.GlobalScheduler), but the inspector can still have ended the attempt and
// queued it for cleanup between the dispatch and the callback. Any terminal
// state counts, not just cleaned: proceeding would either mutate segment
// metadata cleanup no longer knows about -- clustering persists its result
// segments before recording their IDs on the task, which strands them for good
// -- or create worker output after cleanup has handed the inputs to a
// replacement attempt.
func workerCallbackPreempted(t CompactionTask) bool {
	return isTerminalCompactionTaskState(t.GetTask().GetState())
}

// noWorkerToQuery reports whether there is no owner to ask yet. A clustering
// task carries NodeID 0 through its analyze phase, and any task just pushed back
// to pipelining still sits in the scheduler's running set for one more round --
// check() queries before it re-reads the state. Querying node 0 answers
// ErrNodeNotFound, which abandons the attempt.
func noWorkerToQuery(t CompactionTask) bool {
	return t.GetTask().GetNodeID() <= 0
}

// cleanupAlreadyRan reports whether Clean has nothing left to do. It makes Clean
// idempotent across retries -- and guards any future second caller: doClean's
// resetSegmentCompacting must never run twice, or it could unlock inputs another
// compaction has legitimately re-acquired. Unlike isCompactionTaskCleaned this
// asks only about the cleaned state, never about unknown.
func cleanupAlreadyRan(t CompactionTask) bool {
	return t.GetTask().GetState() == datapb.CompactionTaskState_cleaned
}

// compactionTaskNeedsCleanup reports whether a task still owes its inputs the
// cleanup pass -- every terminal state except cleaned, which already ran it.
func compactionTaskNeedsCleanup(state datapb.CompactionTaskState) bool {
	return isTerminalCompactionTaskState(state) &&
		state != datapb.CompactionTaskState_cleaned
}

// compactionAttemptExhausted reports whether this attempt has used up the
// rebuilds dataCoord.compaction.maxAttempts allows, i.e. whether cleanup will
// stop retrying the work under this trigger and leave it to the periodic one.
//
// RetryTimes is 0 on the original attempt and old+1 on every replacement, so
// attempt number = RetryTimes+1. It is trustworthy because the replan is its
// only writer.
//
// setAttemptEnded reads this to decide the state it writes, and buildReplacement
// reads it for records that predate that state, so "the summary still calls it
// running" and "cleanup will actually rebuild it" cannot disagree.
func compactionAttemptExhausted(task *datapb.CompactionTask) bool {
	maxAttempts := Params.DataCoordCfg.CompactionMaxAttempts.GetAsInt()
	if maxAttempts < 1 {
		maxAttempts = 1
	}
	return int(task.GetRetryTimes())+1 >= maxAttempts
}

// compactionTaskOwedRebuild reports whether cleanup still owes this task a
// rebuild under a fresh plan ID. The answer is the state and nothing else:
// setAttemptEnded already spent the attempt cap when it wrote retrying, and
// dataCoord.compaction.maxAttempts is refreshable -- re-deriving the decision
// here would let a cap lowered mid-flight turn a task cleanup has already
// committed to rebuilding into a settled failure, and let cleanup and the
// trigger summary read different answers from the same record.
//
// timeout is deliberately not included. Nothing writes it any more: every
// worker-reported timeout goes through setAttemptEnded. A persisted timeout can
// only predate this change, and it is settled -- cleanup still releases its
// inputs and the periodic trigger picks the work up again, which is exactly
// what the old code did with the same record.
func compactionTaskOwedRebuild(task *datapb.CompactionTask) bool {
	return task.GetState() == datapb.CompactionTaskState_retrying
}

type compactionTaskOpt func(task *datapb.CompactionTask)

func setNodeID(nodeID int64) compactionTaskOpt {
	return func(task *datapb.CompactionTask) {
		task.NodeID = nodeID
	}
}

func setFailReason(reason string) compactionTaskOpt {
	return func(task *datapb.CompactionTask) {
		task.FailReason = reason
	}
}

func setEndTime(endTime int64) compactionTaskOpt {
	return func(task *datapb.CompactionTask) {
		task.EndTime = endTime
	}
}

func setResultSegments(segments []int64) compactionTaskOpt {
	return func(task *datapb.CompactionTask) {
		task.ResultSegments = segments
	}
}

func setTmpSegments(segments []int64) compactionTaskOpt {
	return func(task *datapb.CompactionTask) {
		task.TmpSegments = segments
	}
}

// compactionMetricNode is the node label for DataCoordCompactionTaskNum.
//
// A task with no owner carries NodeID 0 before it is ever dispatched and
// NullNodeID once an assignment is taken away; both mean "unassigned", and
// collapsing them is what lets a count incremented under one be decremented
// under the other.
func compactionMetricNode(nodeID int64) string {
	if nodeID <= 0 {
		return fmt.Sprintf("%d", NullNodeID)
	}
	return fmt.Sprintf("%d", nodeID)
}

// moveExecutingCompactionMetric moves one task's executing count from the node
// it is currently counted under to the one it has just been assigned to.
//
// The gauge is keyed by node, so every write of NodeID has to move the count
// with it. Without this the count incremented at admission -- when the task has
// no owner yet, because dispatch is asynchronous -- is decremented at
// completion under the worker's real ID, so the unassigned bucket rises without
// bound while every worker's bucket falls negative.
func moveExecutingCompactionMetric(compactionType datapb.CompactionType, from, to int64) {
	fromLabel, toLabel := compactionMetricNode(from), compactionMetricNode(to)
	if fromLabel == toLabel {
		return
	}
	metrics.DataCoordCompactionTaskNum.WithLabelValues(fromLabel, compactionType.String(), metrics.Executing).Dec()
	metrics.DataCoordCompactionTaskNum.WithLabelValues(toLabel, compactionType.String(), metrics.Executing).Inc()
}

// setAttemptEnded records that this attempt ended without succeeding. Which
// state that is IS the decision about what happens next, and it is made here,
// once, from the record itself: retrying while the attempt cap still leaves a
// rebuild, failed once it does not.
//
// Deciding at the moment of failure rather than re-deriving it later is what
// keeps the answer stable. dataCoord.compaction.maxAttempts is refreshable, so
// a cap lowered mid-flight must not retroactively turn a task that is already
// queued for a rebuild into a settled failure -- or the trigger would report an
// outcome cleanup is about to contradict.
func setAttemptEnded() compactionTaskOpt {
	return func(task *datapb.CompactionTask) {
		if compactionAttemptExhausted(task) {
			task.State = datapb.CompactionTaskState_failed
			return
		}
		task.State = datapb.CompactionTaskState_retrying
	}
}

func setState(state datapb.CompactionTaskState) compactionTaskOpt {
	return func(task *datapb.CompactionTask) {
		task.State = state
	}
}

func setStartTime(startTime int64) compactionTaskOpt {
	return func(task *datapb.CompactionTask) {
		task.StartTime = startTime
	}
}

func setCreateTs(createTS uint64) compactionTaskOpt {
	return func(task *datapb.CompactionTask) {
		task.CreateTs = createTS
	}
}

func setLastStateStartTime(lastStateStartTime int64) compactionTaskOpt {
	return func(task *datapb.CompactionTask) {
		task.LastStateStartTime = lastStateStartTime
	}
}

func setAnalyzeTaskID(id int64) compactionTaskOpt {
	return func(task *datapb.CompactionTask) {
		task.AnalyzeTaskID = id
	}
}
