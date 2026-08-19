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

package compactor

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/samber/lo"

	"github.com/milvus-io/milvus/internal/storagev2"
	"github.com/milvus-io/milvus/pkg/v3/metrics"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

const (
	maxTaskQueueNum = 1024

	// terminalTaskTTL bounds how long a finished task's entry stays resident
	// once nothing has collected it. DropCompaction is the fast path and it is
	// best-effort: it is sent once, never retried, and can miss entirely (the
	// node was briefly unreachable, the drop outran the create, DataCoord
	// dropped the record without sending one). This sweep is what makes every
	// one of those bounded instead of resident until the process restarts.
	//
	// It MUST stay well above the window between a plan finishing here and
	// DataCoord collecting its result -- normally a single poll round, since
	// DataCoord queries every running plan continuously. Querying a plan this
	// sweep already reclaimed answers "failed", so reclaiming one DataCoord
	// could still collect would turn a compaction that actually succeeded into
	// a discarded result and a pointless replan. A day of margin covers even a
	// DataCoord stuck retrying the collection.
	terminalTaskTTL = 24 * time.Hour
	// terminalTaskSweepInterval is how often that sweep runs.
	terminalTaskSweepInterval = 10 * time.Minute
)

type Executor interface {
	Start(ctx context.Context)
	Enqueue(task Compactor) (bool, error)
	Slots() int64
	RemoveTask(planID int64)                                // Deprecated in 2.6
	GetResults(planID int64) []*datapb.CompactionPlanResult // Deprecated in 2.6
}

// taskState represents the state of a compaction task
// State transitions:
//   - executing -> completed (success)
//   - executing -> failed (error)
//
// Once a task reaches completed/failed state, it stays there until removed
type taskState struct {
	compactor Compactor
	state     datapb.CompactionTaskState
	result    *datapb.CompactionPlanResult
	// dropped records that DataCoord asked to remove this task while it was
	// still executing. The entry cannot be dropped right then -- the compactor
	// is running and completeTask still needs it -- so the removal is deferred
	// to completion instead of being silently ignored.
	dropped bool
	// finishedAt is when the task reached a terminal state, i.e. when this
	// entry became collectable. Zero while it is still executing. Read only by
	// sweepTerminalTasks.
	finishedAt time.Time
}

type executor struct {
	mu sync.RWMutex

	tasks map[int64]*taskState // planID -> task state

	// Task queue for pending work
	taskCh chan Compactor

	// Slot tracking for resource management
	usingSlots int64

	// Slots(Slots Cap for DataCoord), ExecPool(MaxCompactionConcurrency) are all trying to control concurrency and resource usage,
	// which creates unnecessary complexity. We should use a single resource pool instead.
}

func NewExecutor() *executor {
	return &executor{
		tasks:      make(map[int64]*taskState),
		taskCh:     make(chan Compactor, maxTaskQueueNum),
		usingSlots: 0,
	}
}

func getTaskSlotUsage(task Compactor) int64 {
	// Calculate slot usage
	taskSlotUsage := task.GetSlotUsage()
	// compatible for old datacoord or unexpected request
	if taskSlotUsage <= 0 {
		switch task.GetCompactionType() {
		case datapb.CompactionType_ClusteringCompaction:
			taskSlotUsage = paramtable.Get().DataCoordCfg.ClusteringCompactionSlotUsage.GetAsInt64()
		case datapb.CompactionType_MixCompaction:
			taskSlotUsage = paramtable.Get().DataCoordCfg.MixCompactionSlotUsage.GetAsInt64()
		case datapb.CompactionType_Level0DeleteCompaction:
			taskSlotUsage = paramtable.Get().DataCoordCfg.L0DeleteCompactionSlotUsage.GetAsInt64()
		case datapb.CompactionType_BumpSchemaVersionCompaction:
			taskSlotUsage = paramtable.Get().DataCoordCfg.BumpSchemaVersionCompactionSlotUsage.GetAsInt64()
		}
		mlog.Warn(context.TODO(), "illegal task slot usage, change it to a default value",
			mlog.Int64("illegalSlotUsage", task.GetSlotUsage()),
			mlog.Int64("defaultSlotUsage", taskSlotUsage),
			mlog.String("type", task.GetCompactionType().String()))
	}

	return taskSlotUsage
}

func (e *executor) Enqueue(task Compactor) (bool, error) {
	e.mu.Lock()

	planID := task.GetPlanID()

	// Check for duplicate task
	if _, exists := e.tasks[planID]; exists {
		e.mu.Unlock()
		mlog.Warn(context.TODO(), "duplicated compaction task",
			mlog.Int64("planID", planID),
			mlog.String("channel", task.GetChannelName()))
		return false, merr.WrapErrDuplicatedCompactionTask()
	}

	// Update slots and add task
	e.usingSlots += getTaskSlotUsage(task)
	e.tasks[planID] = &taskState{
		compactor: task,
		state:     datapb.CompactionTaskState_executing,
		result:    nil,
	}
	e.mu.Unlock()

	e.taskCh <- task
	return true, nil
}

// Slots returns the used slots for compaction
func (e *executor) Slots() int64 {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.usingSlots
}

// completeTask updates task state to completed and adjusts slot usage
func (e *executor) completeTask(planID int64, result *datapb.CompactionPlanResult) {
	e.mu.Lock()

	if task, exists := e.tasks[planID]; exists {
		// Update state based on result
		if result != nil {
			task.state = datapb.CompactionTaskState_completed
			task.result = result
		} else {
			task.state = datapb.CompactionTaskState_failed
		}

		task.finishedAt = time.Now()

		// Adjust slot usage
		e.usingSlots -= getTaskSlotUsage(task.compactor)
		if e.usingSlots < 0 {
			e.usingSlots = 0
		}
		// Honor a drop that arrived while this task was still running.
		if task.dropped {
			mlog.Info(context.TODO(), "removing compaction task dropped while it was executing",
				mlog.Int64("planID", planID))
			delete(e.tasks, planID)
		}
		e.mu.Unlock()

		task.compactor.Complete()

		// Publish filesystem metrics after compaction task completion
		storageConfig := task.compactor.GetStorageConfig()
		if _, err := storagev2.PublishFilesystemMetricsWithConfig(storageConfig); err != nil {
			mlog.Warn(context.TODO(), "failed to publish filesystem metrics", mlog.Err(err))
		}
		return
	}

	e.mu.Unlock()
}

func (e *executor) RemoveTask(planID int64) {
	e.mu.Lock()
	defer e.mu.Unlock()

	task, exists := e.tasks[planID]
	if !exists {
		// Either the plan was already collected, or the drop outran its create
		// (CompactionV2 can still be in chunk-manager setup when DataCoord
		// abandons the RPC and drops the plan). In the latter case the late
		// Enqueue installs an entry no drop will ever follow -- the TTL sweep
		// is what reclaims it.
		return
	}
	if task.state == datapb.CompactionTaskState_executing {
		// Cannot drop it now, so remember the request. Without this the entry
		// would stay resident until this DataNode restarts, while DropTask still
		// reported success -- DataCoord would never ask again.
		task.dropped = true
		mlog.Info(context.TODO(), "compaction task drop deferred until it finishes",
			mlog.Int64("planID", planID),
			mlog.String("channel", task.compactor.GetChannelName()))
		return
	}
	mlog.Info(context.TODO(), "Compaction task removed",
		mlog.Int64("planID", planID),
		mlog.String("channel", task.compactor.GetChannelName()),
		mlog.String("state", task.state.String()))
	delete(e.tasks, planID)
}

func (e *executor) Start(ctx context.Context) {
	sweepTicker := time.NewTicker(terminalTaskSweepInterval)
	defer sweepTicker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-sweepTicker.C:
			e.sweepTerminalTasks(ctx)
		case task := <-e.taskCh:
			GetExecPool().Submit(func() (any, error) {
				e.executeTask(task)
				return nil, nil
			})
		}
	}
}

// sweepTerminalTasks reclaims finished entries nothing collected within
// terminalTaskTTL. It is the only reclaim path that depends on nothing outside
// this process: DropCompaction is sent once and never retried, so an entry
// whose drop was lost, outran its create, or was never sent at all would
// otherwise stay resident -- holding its result's binlog lists and its
// compactor's plan -- until the DataNode restarts.
//
// Executing entries are never swept: their compactor is still running and
// completeTask still needs them. The longest compaction budget DataCoord
// allows is an hour, far inside the TTL, so a terminal entry this old has no
// owner left to collect it.
func (e *executor) sweepTerminalTasks(ctx context.Context) {
	e.mu.Lock()
	defer e.mu.Unlock()

	for planID, task := range e.tasks {
		if task.state == datapb.CompactionTaskState_executing {
			continue
		}
		if task.finishedAt.IsZero() || time.Since(task.finishedAt) <= terminalTaskTTL {
			continue
		}
		mlog.Info(ctx, "reclaiming uncollected compaction task entry",
			mlog.Int64("planID", planID),
			mlog.String("state", task.state.String()),
			mlog.Duration("age", time.Since(task.finishedAt)))
		delete(e.tasks, planID)
	}
}

func (e *executor) executeTask(task Compactor) {
	log := mlog.With(
		mlog.Int64("planID", task.GetPlanID()),
		mlog.Int64("collection", task.GetCollection()),
		mlog.String("channel", task.GetChannelName()),
		mlog.String("type", task.GetCompactionType().String()),
	)

	log.Info(context.TODO(), "start to execute compaction")

	result, err := task.Compact()
	if err != nil {
		log.Warn(context.TODO(), "compaction task failed", mlog.Err(err))
		e.completeTask(task.GetPlanID(), nil)
		return
	}

	// Update task with result
	e.completeTask(task.GetPlanID(), result)

	// Emit metrics
	getDataCount := func(binlogs []*datapb.FieldBinlog) int64 {
		count := int64(0)
		for _, binlog := range binlogs {
			for _, fbinlog := range binlog.GetBinlogs() {
				count += fbinlog.GetEntriesNum()
			}
		}
		return count
	}

	var entityCount int64
	var deleteCount int64
	lo.ForEach(result.Segments, func(seg *datapb.CompactionSegment, _ int) {
		entityCount += seg.GetNumOfRows()
		deleteCount += getDataCount(seg.GetDeltalogs())
	})
	metrics.DataNodeWriteDataCount.WithLabelValues(
		paramtable.GetStringNodeID(),
		metrics.CompactionDataSourceLabel,
		metrics.InsertLabel,
		fmt.Sprint(task.GetCollection())).Add(float64(entityCount))
	metrics.DataNodeWriteDataCount.WithLabelValues(
		paramtable.GetStringNodeID(),
		metrics.CompactionDataSourceLabel,
		metrics.DeleteLabel,
		fmt.Sprint(task.GetCollection())).Add(float64(deleteCount))
	log.Info(context.TODO(), "end to execute compaction")
}

func (e *executor) GetResults(planID int64) []*datapb.CompactionPlanResult {
	if planID != 0 {
		result := e.getCompactionResult(planID)
		return []*datapb.CompactionPlanResult{result}
	}
	return e.getAllCompactionResults()
}

func (e *executor) getCompactionResult(planID int64) *datapb.CompactionPlanResult {
	e.mu.RLock()
	defer e.mu.RUnlock()

	if task, exists := e.tasks[planID]; exists {
		if task.result != nil {
			return task.result
		}
		return &datapb.CompactionPlanResult{
			State:  task.state,
			PlanID: planID,
		}
	}

	// Task not found, return failed state
	return &datapb.CompactionPlanResult{
		PlanID: planID,
		State:  datapb.CompactionTaskState_failed,
	}
}

func (e *executor) getAllCompactionResults() []*datapb.CompactionPlanResult {
	e.mu.Lock()
	defer e.mu.Unlock()

	var (
		executing          []int64
		completed          []int64
		completedLevelZero []int64
	)

	results := make([]*datapb.CompactionPlanResult, 0)

	// Collect results from all tasks
	for planID, task := range e.tasks {
		if task.state == datapb.CompactionTaskState_executing {
			executing = append(executing, planID)
			results = append(results, &datapb.CompactionPlanResult{
				State:  datapb.CompactionTaskState_executing,
				PlanID: planID,
			})
		} else if task.result != nil {
			completed = append(completed, planID)
			results = append(results, task.result)

			if task.result.GetType() == datapb.CompactionType_Level0DeleteCompaction {
				completedLevelZero = append(completedLevelZero, planID)
			}
		}
	}

	// Remove completed level zero compaction tasks
	for _, planID := range completedLevelZero {
		delete(e.tasks, planID)
	}

	if len(results) > 0 {
		mlog.Info(context.TODO(), "DataNode Compaction results",
			mlog.Int64s("executing", executing),
			mlog.Int64s("completed", completed),
			mlog.Int64s("completed levelzero", completedLevelZero),
		)
	}

	return results
}
