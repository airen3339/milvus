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
	"time"

	"github.com/cockroachdb/errors"
	"github.com/samber/lo"
	"go.uber.org/atomic"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/internal/compaction"
	"github.com/milvus-io/milvus/internal/datacoord/allocator"
	"github.com/milvus-io/milvus/internal/datacoord/session"
	"github.com/milvus-io/milvus/internal/metastore/kv/binlog"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/taskcommon"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

var _ CompactionTask = (*bumpSchemaVersionTask)(nil)

type bumpSchemaVersionTask struct {
	taskProto atomic.Value // *datapb.CompactionTask
	allocator allocator.Allocator
	meta      CompactionMeta
	ievm      IndexEngineVersionManager
	times     *taskcommon.Times
}

func newBumpSchemaVersionTask(t *datapb.CompactionTask, allocator allocator.Allocator, meta CompactionMeta, ievm IndexEngineVersionManager) *bumpSchemaVersionTask {
	task := &bumpSchemaVersionTask{
		allocator: allocator,
		meta:      meta,
		ievm:      ievm,
		times:     taskcommon.NewTimes(),
	}
	task.taskProto.Store(t)
	return task
}

func (t *bumpSchemaVersionTask) GetTaskID() int64 {
	return t.GetTask().GetPlanID()
}

func (t *bumpSchemaVersionTask) GetTaskType() taskcommon.Type {
	return taskcommon.Compaction
}

func (t *bumpSchemaVersionTask) GetTaskState() taskcommon.State {
	return taskcommon.FromCompactionState(t.GetTask().GetState())
}

func (t *bumpSchemaVersionTask) GetTask() *datapb.CompactionTask {
	return t.taskProto.Load().(*datapb.CompactionTask)
}

func (t *bumpSchemaVersionTask) GetTaskSlot() int64 {
	return paramtable.Get().DataCoordCfg.BumpSchemaVersionCompactionSlotUsage.GetAsInt64()
}

func (t *bumpSchemaVersionTask) SetTaskTime(timeType taskcommon.TimeType, time time.Time) {
	t.times.SetTaskTime(timeType, time)
}

func (t *bumpSchemaVersionTask) GetTaskTime(timeType taskcommon.TimeType) time.Time {
	return timeType.GetTaskTime(t.times)
}

func (t *bumpSchemaVersionTask) GetTaskVersion() int64 {
	return int64(t.GetTask().GetRetryTimes())
}

func (t *bumpSchemaVersionTask) BuildCompactionRequest() (*datapb.CompactionPlan, error) {
	taskProto := t.GetTask()
	if taskProto.GetSchema() == nil {
		return nil, merr.WrapErrIllegalCompactionPlan("schema bump compaction task schema is nil")
	}
	compactionParams, err := compaction.GenerateJSONParams(taskProto.GetSchema())
	if err != nil {
		return nil, err
	}
	plan := &datapb.CompactionPlan{
		PlanID:                    taskProto.GetPlanID(),
		StartTime:                 taskProto.GetStartTime(),
		Type:                      taskProto.GetType(),
		Channel:                   taskProto.GetChannel(),
		CollectionTtl:             taskProto.GetCollectionTtl(),
		TotalRows:                 taskProto.GetTotalRows(),
		Schema:                    taskProto.GetSchema(),
		PreAllocatedSegmentIDs:    taskProto.GetPreAllocatedSegmentIDs(),
		SlotUsage:                 t.GetSlotUsage(),
		MaxSize:                   taskProto.GetMaxSize(),
		JsonParams:                compactionParams,
		CurrentScalarIndexVersion: t.ievm.ResolveScalarIndexVersion(),
	}
	segments := make([]*SegmentInfo, 0, len(taskProto.GetInputSegments()))
	for _, segID := range taskProto.GetInputSegments() {
		segInfo := t.meta.GetHealthySegment(context.TODO(), segID)
		if segInfo == nil {
			return nil, merr.WrapErrSegmentNotFound(segID)
		}
		plan.SegmentBinlogs = append(plan.SegmentBinlogs, &datapb.CompactionSegmentBinlogs{
			SegmentID:           segID,
			CollectionID:        segInfo.GetCollectionID(),
			PartitionID:         segInfo.GetPartitionID(),
			Level:               segInfo.GetLevel(),
			InsertChannel:       segInfo.GetInsertChannel(),
			FieldBinlogs:        segInfo.GetBinlogs(),
			Field2StatslogPaths: segInfo.GetStatslogs(),
			Deltalogs:           segInfo.GetDeltalogs(),
			IsSorted:            segInfo.GetIsSorted(),
			IsSortedByNamespace: segInfo.GetIsSortedByNamespace(),
			StorageVersion:      segInfo.GetStorageVersion(),
			Manifest:            segInfo.GetManifestPath(),
			CommitTimestamp:     segInfo.GetCommitTimestamp(),
		})
		segments = append(segments, segInfo)
	}

	logIDRange, err := PreAllocateBinlogIDs(t.allocator, segments, taskProto.GetSchema())
	if err != nil {
		return nil, err
	}
	plan.PreAllocatedLogIDs = logIDRange
	plan.BeginLogID = logIDRange.Begin
	WrapPluginContext(taskProto.GetCollectionID(), taskProto.GetSchema().GetProperties(), plan)
	return plan, nil
}

func (t *bumpSchemaVersionTask) GetSlotUsage() int64 {
	return t.GetTaskSlot()
}

func (t *bumpSchemaVersionTask) GetLabel() string {
	return fmt.Sprintf("%d-%s", t.GetTask().GetPartitionID(), t.GetTask().GetChannel())
}

func (t *bumpSchemaVersionTask) SetTask(task *datapb.CompactionTask) {
	t.taskProto.Store(task)
}

func (t *bumpSchemaVersionTask) ShadowClone(opts ...compactionTaskOpt) *datapb.CompactionTask {
	cloned := proto.Clone(t.GetTask()).(*datapb.CompactionTask)
	for _, opt := range opts {
		opt(cloned)
	}
	return cloned
}

func (t *bumpSchemaVersionTask) SetNodeID(nodeID int64) error {
	return t.updateAndSaveTaskMeta(setNodeID(nodeID))
}

func (t *bumpSchemaVersionTask) NeedReAssignNodeID() bool {
	return t.GetTask().GetState() == datapb.CompactionTaskState_pipelining && (t.GetTask().GetNodeID() == 0 || t.GetTask().GetNodeID() == NullNodeID)
}

func (t *bumpSchemaVersionTask) saveTaskMeta(task *datapb.CompactionTask) error {
	return t.meta.SaveCompactionTask(context.TODO(), task)
}

func (t *bumpSchemaVersionTask) SaveTaskMeta() error {
	return t.saveTaskMeta(t.GetTask())
}

func (t *bumpSchemaVersionTask) Clean() bool {
	// Runs under the scheduler's per-task lock, handed over by Finalize. The
	// cleaned check makes retries idempotent -- and guards any future second
	// caller: doClean's resetSegmentCompacting must never run twice, or it
	// could unlock inputs another compaction has legitimately re-acquired.
	if t.GetTask().GetState() == datapb.CompactionTaskState_cleaned {
		return true
	}
	return t.doClean() == nil
}

func (t *bumpSchemaVersionTask) doClean() error {
	log := mlog.With(mlog.Int64("triggerID", t.GetTask().GetTriggerID()),
		mlog.Int64("PlanID", t.GetTask().GetPlanID()),
		mlog.FieldCollectionID(t.GetTask().GetCollectionID()))
	err := t.updateAndSaveTaskMeta(setState(datapb.CompactionTaskState_cleaned))
	if err != nil {
		log.Warn(context.TODO(), "bumpSchemaVersionTask fail to updateAndSaveTaskMeta", mlog.Err(err))
		return err
	}
	// resetSegmentCompacting must be the last step of Clean, to make sure resetSegmentCompacting only called once
	// otherwise, it may unlock segments locked by other compaction tasks
	t.resetSegmentCompacting()
	log.Info(context.TODO(), "bumpSchemaVersionTask clean done")
	return nil
}

func (t *bumpSchemaVersionTask) resetSegmentCompacting() {
	t.meta.SetSegmentsCompacting(context.TODO(), t.GetTask().GetInputSegments(), false)
}

func (t *bumpSchemaVersionTask) processFailed() bool {
	return true
}

func (t *bumpSchemaVersionTask) CreateTaskOnWorker(nodeID int64, cluster session.Cluster) {
	// Serialized by the scheduler's per-task lock; see task.GlobalScheduler.
	//
	// Bail out on any terminal state, not just cleaned. The inspector has already
	// decided this task is finished and queued it for cleanup, so proceeding
	// would mutate segment metadata -- clustering persists its result segments
	// before recording their IDs on the task -- that cleanup no longer knows
	// about, stranding those segments for good.
	if isTerminalCompactionTaskState(t.GetTask().GetState()) {
		return
	}
	log := mlog.With(mlog.Int64("triggerID", t.GetTask().GetTriggerID()),
		mlog.Int64("PlanID", t.GetTask().GetPlanID()),
		mlog.FieldCollectionID(t.GetTask().GetCollectionID()),
		mlog.FieldNodeID(nodeID))

	plan, err := t.BuildCompactionRequest()
	if err != nil {
		log.Warn(context.TODO(), "bumpSchemaVersionTask failed to build compaction request", mlog.Err(err))
		err = t.updateAndSaveTaskMeta(setAttemptEnded(), setFailReason(err.Error()))
		if err != nil {
			log.Warn(context.TODO(), "bumpSchemaVersionTask failed to updateAndSaveTaskMeta", mlog.Err(err))
		}
		return
	}

	// See mixCompactionTask.CreateTaskOnWorker: persist the assignment before the
	// RPC so a failed save cannot leave an accepted plan looking unassigned, and
	// stamp LastStateStartTime so the execution budget measures this attempt.
	// The executing gauge is keyed by node, so the count has to move with the
	// assignment being persisted here; see moveExecutingCompactionMetric.
	originNodeID := t.GetTask().GetNodeID()
	if err := t.updateAndSaveTaskMeta(setState(datapb.CompactionTaskState_executing),
		setNodeID(nodeID), setLastStateStartTime(time.Now().Unix())); err != nil {
		log.Warn(context.TODO(), "bumpSchemaVersionTask failed to persist assignment, not sending plan",
			mlog.Int64("planID", t.GetTask().GetPlanID()), mlog.FieldNodeID(nodeID), mlog.Err(err))
		return
	}
	moveExecutingCompactionMetric(t.GetTask().GetType(), originNodeID, nodeID)

	if err = cluster.CreateCompaction(nodeID, plan, t.GetTask().GetCollectionID()); err != nil {
		if errors.Is(err, merr.ErrDuplicatedCompactionTask) {
			// The worker already holds this plan, which proves an earlier attempt
			// of ours was accepted.
			log.Warn(context.TODO(), "bumpSchemaVersionTask plan already running on worker, keeping assignment",
				mlog.Int64("planID", t.GetTask().GetPlanID()), mlog.FieldNodeID(nodeID), mlog.Err(err))
			return
		}
		// See mixCompactionTask.CreateTaskOnWorker: any outcome other than a
		// duplicate -- an explicit refusal or one we cannot read at all -- is
		// handled the same way. A full rewrite takes its output segment ID from
		// the pre-allocated range's begin, and its text index lands on fixed
		// names under a base path derived from it, so a fresh planID and a fresh
		// output range make classifying the refusal correctly unnecessary for
		// safety.
		log.Warn(context.TODO(), "bumpSchemaVersionTask create failed, abandoning attempt for replan",
			mlog.Int64("planID", t.GetTask().GetPlanID()), mlog.FieldNodeID(nodeID), mlog.Err(err))
		abandonAttempt(t, fmt.Sprintf("create failed: %v", err))
		return
	}

	log.Info(context.TODO(), "bumpSchemaVersionTask created task on worker", mlog.Int64("planID", t.GetTask().GetPlanID()),
		mlog.FieldNodeID(nodeID))
}

func (t *bumpSchemaVersionTask) QueryTaskOnWorker(cluster session.Cluster) {
	// Serialized by the scheduler's per-task lock; see task.GlobalScheduler.
	//
	// Bail out on any terminal state, not just cleaned. The inspector has already
	// decided this task is finished and queued it for cleanup, so proceeding
	// would mutate segment metadata -- clustering persists its result segments
	// before recording their IDs on the task -- that cleanup no longer knows
	// about, stranding those segments for good.
	if isTerminalCompactionTaskState(t.GetTask().GetState()) {
		return
	}
	// Nothing to ask before the plan has an owner. A clustering task carries
	// NodeID 0 through its analyze phase, and any task just pushed back to
	// pipelining still sits in the scheduler's running set for one more round --
	// check() queries before it re-reads the state. Querying node 0 answers
	// ErrNodeNotFound, which now abandons the attempt.
	if t.GetTask().GetNodeID() <= 0 {
		return
	}

	log := mlog.With(mlog.Int64("triggerID", t.GetTask().GetTriggerID()),
		mlog.Int64("PlanID", t.GetTask().GetPlanID()),
		mlog.FieldCollectionID(t.GetTask().GetCollectionID()))
	result, err := cluster.QueryCompaction(t.GetTask().GetNodeID(), &datapb.CompactionStateRequest{
		PlanID: t.GetTask().GetPlanID(),
	})
	if err != nil || result == nil {
		// See mixCompactionTask.QueryTaskOnWorker: an unanswered query never
		// re-dispatches this plan; it waits, or abandons the attempt for a replan.
		if errors.Is(err, merr.ErrNodeNotFound) {
			log.Warn(context.TODO(), "bumpSchemaVersionTask worker left the cluster, abandoning attempt for replan",
				mlog.FieldNodeID(t.GetTask().GetNodeID()), mlog.Err(err))
			abandonAttempt(t, "assigned worker left the cluster")
			return
		}
		// Same rule as the create path: an RPC round that ends without an
		// answer ends the attempt; see mixCompactionTask.QueryTaskOnWorker.
		log.Warn(context.TODO(), "bumpSchemaVersionTask query unanswered, abandoning attempt for replan",
			mlog.FieldNodeID(t.GetTask().GetNodeID()), mlog.Err(err))
		abandonAttempt(t, "worker left the query unanswered")
		return
	}
	switch result.GetState() {
	case datapb.CompactionTaskState_completed:
		if len(result.GetSegments()) == 0 {
			log.Warn(context.TODO(), "bumpSchemaVersionTask illegal compaction results: no segments returned")
			if err := t.updateAndSaveTaskMeta(setAttemptEnded(),
				setFailReason("illegal compaction results: no segments returned")); err != nil {
				log.Warn(context.TODO(), "bumpSchemaVersionTask failed to setState failed", mlog.Err(err))
			}
			return
		}
		err = t.meta.ValidateSegmentStateBeforeCompleteCompactionMutation(t.GetTask())
		if err != nil {
			if saveErr := t.updateAndSaveTaskMeta(setAttemptEnded(), setFailReason(err.Error())); saveErr != nil {
				log.Warn(context.TODO(), "bumpSchemaVersionTask failed to setState failed", mlog.Err(saveErr))
			}
			return
		}
		if err := t.saveSegmentMeta(result); err != nil {
			log.Warn(context.TODO(), "bumpSchemaVersionTask failed to save segment meta", mlog.Err(err))
			if errors.Is(err, merr.ErrIllegalCompactionPlan) {
				if saveErr := t.updateAndSaveTaskMeta(setAttemptEnded(),
					setFailReason(err.Error())); saveErr != nil {
					log.Warn(context.TODO(), "bumpSchemaVersionTask failed to setState failed", mlog.Err(saveErr))
				}
			}
			return
		}
		UpdateCompactionSegmentSizeMetrics(result.GetSegments())
		t.processMetaSaved()
	case datapb.CompactionTaskState_pipelining, datapb.CompactionTaskState_executing:
		return
	case datapb.CompactionTaskState_timeout:
		err = t.updateAndSaveTaskMeta(setAttemptEnded())
		if err != nil {
			log.Warn(context.TODO(), "bumpSchemaVersionTask failed to updateAndSaveTaskMeta", mlog.Err(err))
			return
		}
	case datapb.CompactionTaskState_failed:
		log.Warn(context.TODO(), "bumpSchemaVersionTask fail in datanode")
		if err := t.updateAndSaveTaskMeta(setAttemptEnded(),
			setFailReason("compaction failed in datanode")); err != nil {
			log.Warn(context.TODO(), "bumpSchemaVersionTask failed to updateAndSaveTaskMeta", mlog.Err(err))
		}
	default:
		log.Error(context.TODO(), "not support compaction task state", mlog.String("state", result.GetState().String()))
		reason := fmt.Sprintf("unsupported compaction state: %s", result.GetState().String())
		if err = t.updateAndSaveTaskMeta(setAttemptEnded(),
			setFailReason(reason)); err != nil {
			log.Warn(context.TODO(), "bumpSchemaVersionTask failed to updateAndSaveTaskMeta", mlog.Err(err))
			return
		}
	}
}

func (t *bumpSchemaVersionTask) DropTaskOnWorker(cluster session.Cluster) {
	log := mlog.With(mlog.Int64("triggerID", t.GetTask().GetTriggerID()),
		mlog.Int64("PlanID", t.GetTask().GetPlanID()),
		mlog.FieldCollectionID(t.GetTask().GetCollectionID()))
	if err := cluster.DropCompaction(t.GetTask().GetNodeID(), t.GetTask().GetPlanID()); err != nil {
		log.Warn(context.TODO(), "bumpSchemaVersionTask unable to drop compaction plan", mlog.Err(err))
	}
}

// Process performs the task's state machine
// Note: return True means exit this state machine.
// ONLY return True for Completed, Failed, Timeout
func (t *bumpSchemaVersionTask) Process() bool {
	log := mlog.With(mlog.Int64("triggerID", t.GetTask().GetTriggerID()),
		mlog.Int64("PlanID", t.GetTask().GetPlanID()),
		mlog.FieldCollectionID(t.GetTask().GetCollectionID()))
	lastState := t.GetTask().GetState().String()
	processResult := false
	switch t.GetTask().GetState() {
	case datapb.CompactionTaskState_meta_saved:
		processResult = t.processMetaSaved()
	case datapb.CompactionTaskState_completed:
		processResult = t.processCompleted()
	case datapb.CompactionTaskState_failed:
		processResult = t.processFailed()
	case datapb.CompactionTaskState_timeout, datapb.CompactionTaskState_retrying:
		processResult = true
	}
	currentState := t.GetTask().GetState().String()
	if currentState != lastState {
		log.Info(context.TODO(), "schema bump compaction task state changed", mlog.String("lastState", lastState), mlog.String("currentState", currentState))
	}
	return processResult
}

func (t *bumpSchemaVersionTask) saveSegmentMeta(result *datapb.CompactionPlanResult) error {
	log := mlog.With(mlog.Int64("triggerID", t.GetTask().GetTriggerID()),
		mlog.Int64("PlanID", t.GetTask().GetPlanID()),
		mlog.FieldCollectionID(t.GetTask().GetCollectionID()))
	if err := binlog.CompressCompactionBinlogs(result.GetSegments()); err != nil {
		return err
	}
	newSegments, metricMutation, err := t.meta.CompleteCompactionMutation(context.TODO(), t.GetTask(), result)
	if err != nil {
		return err
	}
	newSegmentIDs := lo.Map(newSegments, func(s *SegmentInfo, _ int) UniqueID { return s.GetID() })
	metricMutation.commit()
	for _, newSegID := range newSegmentIDs {
		select {
		case getBuildIndexChSingleton() <- newSegID:
		default:
		}
	}

	err = t.updateAndSaveTaskMeta(setState(datapb.CompactionTaskState_meta_saved), setResultSegments(newSegmentIDs))
	if err != nil {
		log.Warn(context.TODO(), "bumpSchemaVersionTask failed to setState meta saved", mlog.Err(err))
		return err
	}
	log.Info(context.TODO(), "bumpSchemaVersionTask success to save segment meta")
	return nil
}

func (t *bumpSchemaVersionTask) processMetaSaved() bool {
	err := t.updateAndSaveTaskMeta(setState(datapb.CompactionTaskState_completed))
	if err != nil {
		mlog.Warn(context.TODO(), "bumpSchemaVersionTask unable to processMetaSaved",
			mlog.Int64("planID", t.GetTask().GetPlanID()),
			mlog.Err(err))
		return false
	}
	return t.processCompleted()
}

func (t *bumpSchemaVersionTask) processCompleted() bool {
	log := mlog.With(mlog.Int64("triggerID", t.GetTask().GetTriggerID()),
		mlog.Int64("PlanID", t.GetTask().GetPlanID()),
		mlog.FieldCollectionID(t.GetTask().GetCollectionID()))
	log.Info(context.TODO(), "bumpSchemaVersionTask processCompleted done")
	return true
}

func (t *bumpSchemaVersionTask) updateAndSaveTaskMeta(opts ...compactionTaskOpt) error {
	// if task state is completed, cleaned, failed, timeout, then do append end time and save
	if t.GetTask().State == datapb.CompactionTaskState_completed ||
		t.GetTask().State == datapb.CompactionTaskState_cleaned ||
		t.GetTask().State == datapb.CompactionTaskState_failed ||
		t.GetTask().State == datapb.CompactionTaskState_timeout {
		ts := time.Now().Unix()
		opts = append(opts, setEndTime(ts))
	}

	task := t.ShadowClone(opts...)
	err := t.saveTaskMeta(task)
	if err != nil {
		return err
	}
	t.SetTask(task)
	return nil
}
