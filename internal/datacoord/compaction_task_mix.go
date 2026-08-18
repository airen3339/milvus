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
	"github.com/milvus-io/milvus/internal/util/fileresource"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/taskcommon"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

var _ CompactionTask = (*mixCompactionTask)(nil)

type mixCompactionTask struct {
	taskProto atomic.Value // *datapb.CompactionTask

	allocator allocator.Allocator
	meta      CompactionMeta

	ievm IndexEngineVersionManager

	times *taskcommon.Times

	slotUsage atomic.Int64
}

func (t *mixCompactionTask) GetTaskID() int64 {
	return t.GetTask().GetPlanID()
}

func (t *mixCompactionTask) GetTaskType() taskcommon.Type {
	return taskcommon.Compaction
}

func (t *mixCompactionTask) GetTaskState() taskcommon.State {
	return taskcommon.FromCompactionState(t.GetTask().GetState())
}

func (t *mixCompactionTask) GetTaskSlot() int64 {
	slotUsage := t.slotUsage.Load()
	if slotUsage == 0 {
		slotUsage = paramtable.Get().DataCoordCfg.MixCompactionSlotUsage.GetAsInt64()
		if t.GetTask().GetType() == datapb.CompactionType_SortCompaction {
			segment := t.meta.GetHealthySegment(context.Background(), t.GetTask().GetInputSegments()[0])
			if segment != nil {
				segSize := segment.getSegmentSize()
				slotUsage = calculateStatsTaskSlot(segSize)
				mlog.Info(context.TODO(), "mixCompactionTask get task slot",
					mlog.Int64("segment size", segSize), mlog.Int64("task slot", slotUsage))
			}
		}
		t.slotUsage.Store(slotUsage)
	}
	return slotUsage
}

func (t *mixCompactionTask) SetTaskTime(timeType taskcommon.TimeType, time time.Time) {
	t.times.SetTaskTime(timeType, time)
}

func (t *mixCompactionTask) GetTaskTime(timeType taskcommon.TimeType) time.Time {
	return timeType.GetTaskTime(t.times)
}

func (t *mixCompactionTask) GetTaskVersion() int64 {
	return int64(t.GetTask().GetRetryTimes())
}

func (t *mixCompactionTask) CreateTaskOnWorker(nodeID int64, cluster session.Cluster) {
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

	plan, err := t.BuildCompactionRequest()
	if err != nil {
		mlog.Warn(context.TODO(), "mixCompactionTask failed to build compaction request", mlog.Err(err))
		err = t.updateAndSaveTaskMeta(setAttemptEnded(), setFailReason(err.Error()))
		if err != nil {
			mlog.Warn(context.TODO(), "mixCompactionTask failed to updateAndSaveTaskMeta", mlog.Err(err))
		}
		return
	}

	// Persist the assignment before the RPC. If the worker accepts and this save
	// were to fail afterwards, the task would stay pipelining in memory and the
	// scheduler would hand the same plan -- same output segment IDs, same planID
	// -- to a second node. Saving first makes the failure safe: nothing has been
	// sent, so the task simply waits for its next dispatch.
	//
	// LastStateStartTime is stamped here, on entry to executing, so the field
	// marks when this worker took the plan rather than when the work was queued.
	// The executing gauge is keyed by node, so the count has to move with the
	// assignment being persisted here; see moveExecutingCompactionMetric.
	originNodeID := t.GetTask().GetNodeID()
	if err := t.updateAndSaveTaskMeta(setState(datapb.CompactionTaskState_executing),
		setNodeID(nodeID), setLastStateStartTime(time.Now().Unix())); err != nil {
		mlog.Warn(context.TODO(), "mixCompactionTask failed to persist assignment, not sending plan",
			mlog.Int64("planID", t.GetTask().GetPlanID()), mlog.FieldNodeID(nodeID), mlog.Err(err))
		return
	}
	moveExecutingCompactionMetric(t.GetTask().GetType(), originNodeID, nodeID)

	if err = cluster.CreateCompaction(nodeID, plan, t.GetTask().GetCollectionID()); err != nil {
		if errors.Is(err, merr.ErrDuplicatedCompactionTask) {
			// The worker already holds this plan, so an earlier attempt of ours
			// was accepted and the RPC layer merely retried a request whose
			// response was lost. Keep the assignment; the query path takes over.
			mlog.Warn(context.TODO(), "mixCompactionTask plan already running on worker, keeping assignment",
				mlog.Int64("planID", t.GetTask().GetPlanID()), mlog.FieldNodeID(nodeID), mlog.Err(err))
			return
		}
		// Any other outcome -- an explicit refusal or one we cannot read at all --
		// is handled the same way: abandon this attempt and rebuild the work
		// under a fresh planID. Reusing this planID after a confirmed refusal
		// would save an allocation, but only if the refusal is classified
		// correctly; a fresh planID makes that classification unnecessary, since
		// two executions under different planIDs can never collide on
		// plan-derived artifact names.
		mlog.Warn(context.TODO(), "mixCompactionTask create failed, abandoning attempt for replan",
			mlog.Int64("planID", t.GetTask().GetPlanID()), mlog.FieldNodeID(nodeID), mlog.Err(err))
		abandonAttempt(t, fmt.Sprintf("create failed: %v", err))
		return
	}
	mlog.Info(context.TODO(), "mixCompactionTask notify compaction tasks to DataNode")
}

func (t *mixCompactionTask) QueryTaskOnWorker(cluster session.Cluster) {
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

	result, err := cluster.QueryCompaction(t.GetTask().GetNodeID(), &datapb.CompactionStateRequest{
		PlanID: t.GetTask().GetPlanID(),
	})
	if err != nil || result == nil {
		log := mlog.With(mlog.Int64("planID", t.GetTask().GetPlanID()),
			mlog.FieldNodeID(t.GetTask().GetNodeID()))
		// A query never carries a refusal: either the worker answered about this
		// plan, or we learned nothing. Learning nothing does not mean the worker
		// stopped, so the plan is never handed to a second node -- we either wait
		// for the next round or abandon the attempt for a replan.
		//
		// A nil result with no error is treated the same way. The current
		// DataNode always answers a non-zero plan ID with exactly one result
		// carrying that ID, synthesizing a failed one when it does not know the
		// plan, so nil should be unreachable -- but "unreachable" is a property
		// of the peer's code, not of ours.
		if errors.Is(err, merr.ErrNodeNotFound) {
			// DataCoord's registry lost the node. That says nothing about the
			// process, which deregisters from etcd before tearing down its
			// running compactions -- so a rolling upgrade lands here while the
			// worker is still writing. Give up on this attempt, replan.
			log.Warn(context.TODO(), "mixCompactionTask worker left the cluster, abandoning attempt for replan", mlog.Err(err))
			abandonAttempt(t, "assigned worker left the cluster")
			return
		}
		// One rule for every RPC round, same as the create path: a round that
		// ends without an answer ends the attempt. The query already spent
		// dataCoord.requestTimeoutSeconds on an operation a healthy worker
		// answers in microseconds; waiting more rounds holds the inputs locked
		// with no convergence in sight, since a node that keeps renewing its
		// session while black-holing RPCs never turns into ErrNodeNotFound.
		// Abandoning is cheap by design -- the replan cannot collide with
		// whatever the worker is still doing -- and dataCoord.compaction.maxAttempts
		// bounds the churn.
		log.Warn(context.TODO(), "mixCompactionTask query unanswered, abandoning attempt for replan", mlog.Err(err))
		abandonAttempt(t, "worker left the query unanswered")
		return
	}
	switch result.GetState() {
	case datapb.CompactionTaskState_completed:
		if len(result.GetSegments()) == 0 {
			mlog.Info(context.TODO(), "compaction result is empty, all data may have been deleted")
		}
		err = t.meta.ValidateSegmentStateBeforeCompleteCompactionMutation(t.GetTask())
		if err != nil {
			t.updateAndSaveTaskMeta(setAttemptEnded(), setFailReason(err.Error()))
			return
		}
		if err := t.saveSegmentMeta(result); err != nil {
			mlog.Warn(context.TODO(), "mixCompactionTask failed to save segment meta", mlog.Err(err))
			if errors.Is(err, merr.ErrIllegalCompactionPlan) {
				err = t.updateAndSaveTaskMeta(setAttemptEnded())
				if err != nil {
					mlog.Warn(context.TODO(), "mixCompactionTask failed to setState failed", mlog.Err(err))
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
			mlog.Warn(context.TODO(), "update clustering compaction task meta failed", mlog.Err(err))
			return
		}
	case datapb.CompactionTaskState_failed:
		mlog.Info(context.TODO(), "mixCompactionTask fail in datanode")
		err := t.updateAndSaveTaskMeta(setAttemptEnded())
		if err != nil {
			mlog.Warn(context.TODO(), "fail to updateAndSaveTaskMeta")
		}
	default:
		mlog.Error(context.TODO(), "not support compaction task state", mlog.String("state", result.GetState().String()))
		err = t.updateAndSaveTaskMeta(setAttemptEnded())
		if err != nil {
			mlog.Warn(context.TODO(), "update clustering compaction task meta failed", mlog.Err(err))
			return
		}
	}
}

func (t *mixCompactionTask) DropTaskOnWorker(cluster session.Cluster) {
	if err := cluster.DropCompaction(t.GetTask().GetNodeID(), t.GetTask().GetPlanID()); err != nil {
		mlog.Warn(context.TODO(), "mixCompactionTask processCompleted unable to drop compaction plan")
	}
}

func (t *mixCompactionTask) GetTask() *datapb.CompactionTask {
	task := t.taskProto.Load()
	if task == nil {
		return nil
	}
	return task.(*datapb.CompactionTask)
}

func newMixCompactionTask(t *datapb.CompactionTask,
	allocator allocator.Allocator,
	meta CompactionMeta,
	ievm IndexEngineVersionManager,
) *mixCompactionTask {
	task := &mixCompactionTask{
		allocator: allocator,
		meta:      meta,
		ievm:      ievm,
		times:     taskcommon.NewTimes(),
	}
	task.taskProto.Store(t)
	return task
}

func (t *mixCompactionTask) processMetaSaved() bool {
	if err := t.updateAndSaveTaskMeta(setState(datapb.CompactionTaskState_completed)); err != nil {
		mlog.Warn(context.TODO(), "mixCompactionTask failed to proccessMetaSaved", mlog.Err(err))
		return false
	}

	return t.processCompleted()
}

func (t *mixCompactionTask) saveTaskMeta(task *datapb.CompactionTask) error {
	return t.meta.SaveCompactionTask(context.TODO(), task)
}

func (t *mixCompactionTask) SaveTaskMeta() error {
	return t.saveTaskMeta(t.GetTask())
}

func (t *mixCompactionTask) saveSegmentMeta(result *datapb.CompactionPlanResult) error {
	if err := binlog.CompressCompactionBinlogs(result.GetSegments()); err != nil {
		return err
	}
	// Also prepare metric updates.
	newSegments, metricMutation, err := t.meta.CompleteCompactionMutation(context.TODO(), t.taskProto.Load().(*datapb.CompactionTask), result)
	if err != nil {
		return err
	}
	// Apply metrics after successful meta update.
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
		mlog.Warn(context.TODO(), "mixCompaction failed to setState meta saved", mlog.Err(err))
		return err
	}
	mlog.Info(context.TODO(), "mixCompactionTask success to save segment meta")
	return nil
}

// Note: return True means exit this state machine.
// ONLY return True for Completed, Failed or Timeout
func (t *mixCompactionTask) Process() bool {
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
		mlog.Info(context.TODO(), "mix compaction task state changed", mlog.String("lastState", lastState), mlog.String("currentState", currentState))
	}
	return processResult
}

func (t *mixCompactionTask) GetLabel() string {
	return fmt.Sprintf("%d-%s", t.taskProto.Load().(*datapb.CompactionTask).PartitionID, t.GetTask().GetChannel())
}

func (t *mixCompactionTask) NeedReAssignNodeID() bool {
	return t.GetTask().GetState() == datapb.CompactionTaskState_pipelining && (t.GetTask().GetNodeID() == 0 || t.GetTask().GetNodeID() == NullNodeID)
}

func (t *mixCompactionTask) processCompleted() bool {
	// Releasing the input segments is deliberately left to doClean, which is the
	// single place that does it. A completed task always reaches cleanup, and
	// unlocking here as well would mean unlocking twice: by the second call the
	// segments may already belong to another compaction that legitimately
	// re-acquired them.
	mlog.Info(context.TODO(), "mixCompactionTask processCompleted done")
	return true
}

func (t *mixCompactionTask) resetSegmentCompacting() {
	t.meta.SetSegmentsCompacting(context.TODO(), t.taskProto.Load().(*datapb.CompactionTask).GetInputSegments(), false)
}

func (t *mixCompactionTask) ShadowClone(opts ...compactionTaskOpt) *datapb.CompactionTask {
	taskClone := proto.Clone(t.GetTask()).(*datapb.CompactionTask)
	for _, opt := range opts {
		opt(taskClone)
	}
	return taskClone
}

func (t *mixCompactionTask) processFailed() bool {
	return true
}

func (t *mixCompactionTask) Clean() bool {
	// Runs under the scheduler's per-task lock, handed over by Finalize. The
	// cleaned check makes retries idempotent -- and guards any future second
	// caller: doClean's resetSegmentCompacting must never run twice, or it
	// could unlock inputs another compaction has legitimately re-acquired.
	if t.GetTask().GetState() == datapb.CompactionTaskState_cleaned {
		return true
	}
	return t.doClean() == nil
}

// doClean settles what a terminated task owes its inputs. For a sort task that
// is exactly one thing: give the segment lock back, so the segment becomes
// eligible for another sort. It deliberately does not touch IsInvisible --
// that flag means "this segment still owes a sort", and its only exit is a
// sorted replacement being published. Cleanup releasing it would put an
// unsorted, unindexable segment on the sealed query path (index_inspector.go
// skips unsorted segments) instead of letting the trigger re-sort it.
func (t *mixCompactionTask) doClean() error {
	err := t.updateAndSaveTaskMeta(setState(datapb.CompactionTaskState_cleaned))
	if err != nil {
		mlog.Warn(context.TODO(), "mixCompactionTask fail to updateAndSaveTaskMeta", mlog.Err(err))
		return err
	}
	// resetSegmentCompacting must be the last step of Clean, to make sure resetSegmentCompacting only called once
	// otherwise, it may unlock segments locked by other compaction tasks.
	// It is also what re-arms the segment: canTriggerSortCompaction requires
	// !isCompacting, so a task that never reaches here leaves its input
	// permanently ineligible for a retry.
	t.resetSegmentCompacting()
	mlog.Info(context.TODO(), "mixCompactionTask clean done")
	return nil
}

func (t *mixCompactionTask) updateAndSaveTaskMeta(opts ...compactionTaskOpt) error {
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

func (t *mixCompactionTask) SetNodeID(id UniqueID) error {
	return t.updateAndSaveTaskMeta(setNodeID(id))
}

func (t *mixCompactionTask) SetTask(task *datapb.CompactionTask) {
	t.taskProto.Store(task)
}

func (t *mixCompactionTask) BuildCompactionRequest() (*datapb.CompactionPlan, error) {
	taskProto := t.taskProto.Load().(*datapb.CompactionTask)
	taskSchema := taskProto.GetSchema()
	if taskSchema == nil {
		return nil, merr.WrapErrIllegalCompactionPlan("compaction task schema is nil")
	}
	taskSchemaVersion := taskSchema.GetVersion()
	compactionParams, err := compaction.GenerateJSONParams(taskSchema)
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
		Schema:                    taskSchema,
		PreAllocatedSegmentIDs:    taskProto.GetPreAllocatedSegmentIDs(),
		SlotUsage:                 t.GetSlotUsage(),
		MaxSize:                   taskProto.GetMaxSize(),
		JsonParams:                compactionParams,
		CurrentScalarIndexVersion: t.ievm.ResolveScalarIndexVersion(),
	}

	// Both SortCompaction and MixCompaction build text indexes inline and need the analyzer resources in ref mode.
	if fileresource.IsRefMode(paramtable.Get().CommonCfg.DNFileResourceMode.GetValue()) &&
		(taskProto.GetType() == datapb.CompactionType_SortCompaction || taskProto.GetType() == datapb.CompactionType_MixCompaction) &&
		len(taskSchema.GetFileResourceIds()) > 0 {
		resources, err := t.meta.GetFileResources(context.Background(), taskSchema.GetFileResourceIds()...)
		if err != nil {
			mlog.Warn(context.TODO(), "get file resources for collection failed", mlog.Int64("collectionID", taskProto.GetCollectionID()), mlog.Err(err))
			return nil, merr.Wrap(err, "get file resources for compaction failed")
		}
		plan.FileResources = resources
	}

	segIDMap := make(map[int64][]*datapb.FieldBinlog, len(plan.SegmentBinlogs))
	segments := make([]*SegmentInfo, 0, len(taskProto.GetInputSegments()))
	for _, segID := range taskProto.GetInputSegments() {
		segInfo := t.meta.GetHealthySegment(context.TODO(), segID)
		if segInfo == nil {
			return nil, merr.WrapErrSegmentNotFound(segID)
		}
		if taskSchemaVersion < segInfo.GetSchemaVersion() {
			return nil, merr.WrapErrIllegalCompactionPlanMsg("compaction task schema version %d is older than input segment %d schema version %d", taskSchemaVersion, segInfo.GetID(), segInfo.GetSchemaVersion())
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
		segIDMap[segID] = segInfo.GetDeltalogs()
		segments = append(segments, segInfo)
	}

	logIDRange, err := PreAllocateBinlogIDs(t.allocator, segments, taskSchema)
	if err != nil {
		return nil, err
	}
	plan.PreAllocatedLogIDs = logIDRange
	// BeginLogID is deprecated, but still assign it for compatibility.
	plan.BeginLogID = logIDRange.Begin

	WrapPluginContext(taskProto.GetCollectionID(), taskSchema.GetProperties(), plan)

	mlog.Info(context.TODO(), "Compaction handler refreshed mix compaction plan", mlog.Int64("maxSize", plan.GetMaxSize()),
		mlog.Any("PreAllocatedLogIDs", logIDRange), mlog.Any("segID2DeltaLogs", segIDMap))
	return plan, nil
}

func (t *mixCompactionTask) GetSlotUsage() int64 {
	return t.GetTaskSlot()
}
