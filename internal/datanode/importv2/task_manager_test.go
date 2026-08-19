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

package importv2

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"

	"github.com/milvus-io/milvus/internal/mocks"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
)

func TestTaskManager_TerminalTaskRetention(t *testing.T) {
	now := time.Unix(100, 0)
	manager := newTaskManager(time.Hour, func() time.Time { return now })
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	task := &ImportTask{
		ImportTaskV2: &datapb.ImportTaskV2{
			TaskID: 1,
			State:  datapb.ImportTaskStateV2_Pending,
		},
		ctx:    ctx,
		cancel: cancel,
	}
	manager.Add(task)

	// Running tasks are never aged out, even after the retention interval.
	now = now.Add(2 * time.Hour)
	manager.Sweep()
	assert.NotNil(t, manager.Get(task.GetTaskID()))

	manager.Update(task, UpdateState(datapb.ImportTaskStateV2_Completed))
	now = now.Add(59 * time.Minute)
	assert.NotNil(t, manager.Get(task.GetTaskID()))

	now = now.Add(time.Minute)
	manager.Sweep()
	assert.Nil(t, manager.Get(task.GetTaskID()))
}

// The sweep reclaims the worker-side record and nothing else. It must never
// delete the objects an attempt wrote: copy targets are a pure function of the
// target segment ID, so an abandoned attempt shares every key with the attempt
// that replaced it. Installing no MultiRemove expectation is the assertion --
// any object deletion fails the test through the mock.
func TestTaskManager_SweepReclaimsRecordsWithoutDeletingObjects(t *testing.T) {
	now := time.Unix(100, 0)
	manager := newTaskManager(time.Hour, func() time.Time { return now })
	targetCM := mocks.NewChunkManager(t)

	newCopyTask := func(taskID int64, state datapb.ImportTaskStateV2, files []string) *CopySegmentTask {
		ctx, cancel := context.WithCancel(context.Background())
		return &CopySegmentTask{
			ctx:         ctx,
			cancel:      cancel,
			taskID:      taskID,
			state:       state,
			targetCM:    targetCM,
			copiedFiles: append([]string(nil), files...),
		}
	}
	failedTask := newCopyTask(1, datapb.ImportTaskStateV2_Failed, []string{"failed-1", "failed-2"})
	retryTask := newCopyTask(2, datapb.ImportTaskStateV2_Retry, []string{"retry-1"})
	completedTask := newCopyTask(3, datapb.ImportTaskStateV2_Completed, []string{"completed-1"})
	inProgress := newCopyTask(4, datapb.ImportTaskStateV2_InProgress, []string{"in-progress-1"})
	manager.Add(failedTask)
	manager.Add(retryTask)
	manager.Add(completedTask)
	manager.Add(inProgress)

	// Before the retention elapses nothing is reclaimed.
	manager.Sweep()
	manager.mu.RLock()
	_, failedRetained := manager.tasks[failedTask.GetTaskID()]
	manager.mu.RUnlock()
	assert.True(t, failedRetained, "a terminal task is retained until the retention elapses")

	now = now.Add(time.Hour)
	manager.Sweep()

	manager.mu.RLock()
	_, failedRetained = manager.tasks[failedTask.GetTaskID()]
	_, failedStillTracked := manager.terminalAt[failedTask.GetTaskID()]
	_, retryRetained := manager.tasks[retryTask.GetTaskID()]
	_, completedRetained := manager.tasks[completedTask.GetTaskID()]
	_, inProgressRetained := manager.tasks[inProgress.GetTaskID()]
	manager.mu.RUnlock()
	assert.False(t, failedRetained, "an expired terminal record is reclaimed")
	assert.False(t, failedStillTracked, "and stops being tracked for the next sweep")
	assert.False(t, retryRetained)
	assert.False(t, completedRetained)
	assert.True(t, inProgressRetained, "a task still executing is never swept")
}

func TestTaskManager_RPCPathsDoNotSweepTerminalTasks(t *testing.T) {
	now := time.Unix(100, 0)
	manager := newTaskManager(time.Hour, func() time.Time { return now })
	targetCM := mocks.NewChunkManager(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	expired := &CopySegmentTask{
		ctx:         ctx,
		cancel:      cancel,
		taskID:      1,
		state:       datapb.ImportTaskStateV2_Failed,
		targetCM:    targetCM,
		copiedFiles: []string{"must-not-be-removed-on-an-rpc-path"},
	}
	manager.Add(expired)
	now = now.Add(time.Hour)

	// No MultiRemove expectation is installed: any implicit sweep from these
	// methods fails the test immediately through the mock.
	manager.Update(expired, UpdateReason("still retained"))
	assert.NotNil(t, manager.Get(expired.GetTaskID()))
	assert.Len(t, manager.GetBy(), 1)
	manager.Add(&ImportTask{
		ImportTaskV2: &datapb.ImportTaskV2{TaskID: 2, State: datapb.ImportTaskStateV2_Pending},
		ctx:          ctx,
		cancel:       cancel,
	})
	assert.Len(t, manager.GetBy(), 2)
}

func TestTaskManager_DuplicateAddCancelsLosingTask(t *testing.T) {
	manager := NewTaskManager()
	winnerCtx, winnerCancel := context.WithCancel(context.Background())
	defer winnerCancel()
	loserCtx, loserCancel := context.WithCancel(context.Background())

	winner := &ImportTask{
		ImportTaskV2: &datapb.ImportTaskV2{TaskID: 1, State: datapb.ImportTaskStateV2_Pending},
		ctx:          winnerCtx,
		cancel:       winnerCancel,
	}
	loser := &ImportTask{
		ImportTaskV2: &datapb.ImportTaskV2{TaskID: 1, State: datapb.ImportTaskStateV2_Pending},
		ctx:          loserCtx,
		cancel:       loserCancel,
	}
	manager.Add(winner)
	manager.Add(loser)

	select {
	case <-loserCtx.Done():
	default:
		t.Fatal("duplicate Add must cancel the losing task instance")
	}
	select {
	case <-winnerCtx.Done():
		t.Fatal("duplicate Add must not cancel the registered owner")
	default:
	}
	assert.Same(t, winner, manager.Get(winner.GetTaskID()))
}

func TestTaskManager_StaleAttemptCannotUpdateReusedTaskID(t *testing.T) {
	manager := NewTaskManager()
	oldCtx, oldCancel := context.WithCancel(context.Background())
	oldTask := &ImportTask{
		ImportTaskV2: &datapb.ImportTaskV2{
			TaskID: 1,
			State:  datapb.ImportTaskStateV2_Pending,
		},
		ctx:    oldCtx,
		cancel: oldCancel,
	}
	manager.Add(oldTask)
	manager.Update(oldTask, UpdateState(datapb.ImportTaskStateV2_InProgress))

	// Model a worker that has passed its final cancellation check but has not
	// published its terminal result yet.
	releaseOldWorker := make(chan struct{})
	oldWorkerDone := make(chan struct{})
	go func() {
		defer close(oldWorkerDone)
		<-releaseOldWorker
		manager.Update(oldTask,
			UpdateState(datapb.ImportTaskStateV2_Failed),
			UpdateReason("stale attempt failed"),
		)
	}()

	manager.Remove(oldTask.GetTaskID())
	select {
	case <-oldCtx.Done():
	default:
		t.Fatal("removing a task must cancel its executing owner")
	}

	newCtx, newCancel := context.WithCancel(context.Background())
	defer newCancel()
	newTask := &ImportTask{
		ImportTaskV2: &datapb.ImportTaskV2{
			TaskID: 1,
			State:  datapb.ImportTaskStateV2_Pending,
		},
		ctx:    newCtx,
		cancel: newCancel,
	}
	manager.Add(newTask)

	close(releaseOldWorker)
	<-oldWorkerDone

	got := manager.Get(newTask.GetTaskID())
	assert.Equal(t, datapb.ImportTaskStateV2_Pending, got.GetState())
	assert.Empty(t, got.GetReason())

	manager.Update(newTask, UpdateState(datapb.ImportTaskStateV2_InProgress))
	assert.Equal(t, datapb.ImportTaskStateV2_InProgress, manager.Get(newTask.GetTaskID()).GetState())
}

func TestTaskManager_UpdateIfStateIsAtomicWithOwnerAndState(t *testing.T) {
	manager := NewTaskManager()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	task := &ImportTask{
		ImportTaskV2: &datapb.ImportTaskV2{
			TaskID: 1,
			State:  datapb.ImportTaskStateV2_Pending,
		},
		ctx:    ctx,
		cancel: cancel,
	}
	manager.Add(task)
	manager.Update(task, UpdateState(datapb.ImportTaskStateV2_Failed))

	updated := manager.UpdateIfState(task, datapb.ImportTaskStateV2_InProgress,
		UpdateState(datapb.ImportTaskStateV2_Completed))
	assert.False(t, updated)
	assert.Equal(t, datapb.ImportTaskStateV2_Failed, manager.Get(task.GetTaskID()).GetState())

	manager.Remove(task.GetTaskID())
	replacementCtx, replacementCancel := context.WithCancel(context.Background())
	defer replacementCancel()
	replacement := &ImportTask{
		ImportTaskV2: &datapb.ImportTaskV2{
			TaskID: 1,
			State:  datapb.ImportTaskStateV2_InProgress,
		},
		ctx:    replacementCtx,
		cancel: replacementCancel,
	}
	manager.Add(replacement)

	updated = manager.UpdateIfState(task, datapb.ImportTaskStateV2_InProgress,
		UpdateState(datapb.ImportTaskStateV2_Completed))
	assert.False(t, updated)
	assert.Equal(t, datapb.ImportTaskStateV2_InProgress, manager.Get(replacement.GetTaskID()).GetState())
	assert.True(t, manager.UpdateIfState(replacement, datapb.ImportTaskStateV2_InProgress,
		UpdateState(datapb.ImportTaskStateV2_Completed)))
	assert.Equal(t, datapb.ImportTaskStateV2_Completed, manager.Get(replacement.GetTaskID()).GetState())
}

func TestImportManager(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	manager := NewTaskManager()
	task1 := &ImportTask{
		ImportTaskV2: &datapb.ImportTaskV2{
			JobID:        1,
			TaskID:       2,
			CollectionID: 3,
			SegmentIDs:   []int64{5, 6},
			NodeID:       7,
			State:        datapb.ImportTaskStateV2_Pending,
		},
		ctx:    ctx,
		cancel: cancel,
	}
	manager.Add(task1)
	manager.Add(task1)
	res := manager.Get(task1.GetTaskID())
	assert.Equal(t, task1, res)

	task2 := &ImportTask{
		ImportTaskV2: &datapb.ImportTaskV2{
			JobID:        1,
			TaskID:       8,
			CollectionID: 3,
			SegmentIDs:   []int64{5, 6},
			NodeID:       7,
			State:        datapb.ImportTaskStateV2_Completed,
		},
		ctx:    ctx,
		cancel: cancel,
	}
	manager.Add(task2)

	tasks := manager.GetBy()
	assert.Equal(t, 2, len(tasks))
	tasks = manager.GetBy(WithStates(datapb.ImportTaskStateV2_Completed))
	assert.Equal(t, 1, len(tasks))
	assert.Equal(t, task2.GetTaskID(), tasks[0].GetTaskID())

	// check idempotency
	manager.Add(task2)
	tasks = manager.GetBy(WithStates(datapb.ImportTaskStateV2_Completed))
	assert.Equal(t, 1, len(tasks))
	assert.Equal(t, task2.GetTaskID(), tasks[0].GetTaskID())
	assert.True(t, task2 == tasks[0])

	manager.Update(task1, UpdateState(datapb.ImportTaskStateV2_Failed))
	task := manager.Get(task1.GetTaskID())
	assert.Equal(t, datapb.ImportTaskStateV2_Failed, task.GetState())

	manager.Remove(task1.GetTaskID())
	tasks = manager.GetBy()
	assert.Equal(t, 1, len(tasks))
	manager.Remove(10)
	tasks = manager.GetBy()
	assert.Equal(t, 1, len(tasks))
}

func TestImportManager_L0(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())

	t.Run("l0 preimport", func(t *testing.T) {
		manager := NewTaskManager()
		task := &L0PreImportTask{
			PreImportTask: &datapb.PreImportTask{
				JobID:        1,
				TaskID:       2,
				CollectionID: 3,
				NodeID:       7,
				State:        datapb.ImportTaskStateV2_Pending,
				FileStats: []*datapb.ImportFileStats{{
					TotalRows: 50,
				}},
			},
			ctx:    ctx,
			cancel: cancel,
		}
		manager.Add(task)
		res := manager.Get(task.GetTaskID())
		assert.Equal(t, task, res)

		reason := "mock reason"
		manager.Update(task, UpdateState(datapb.ImportTaskStateV2_Failed),
			UpdateReason(reason), UpdateFileStat(0, &datapb.ImportFileStats{
				TotalRows: 100,
			}))

		res = manager.Get(task.GetTaskID())
		assert.Equal(t, datapb.ImportTaskStateV2_Failed, res.GetState())
		assert.Equal(t, reason, res.GetReason())
		assert.Equal(t, int64(100), res.(*L0PreImportTask).GetFileStats()[0].GetTotalRows())
	})

	t.Run("l0 import", func(t *testing.T) {
		manager := NewTaskManager()
		task := &L0ImportTask{
			ImportTaskV2: &datapb.ImportTaskV2{
				JobID:        1,
				TaskID:       2,
				CollectionID: 3,
				SegmentIDs:   []int64{5, 6},
				NodeID:       7,
				State:        datapb.ImportTaskStateV2_Pending,
			},
			segmentsInfo: map[int64]*datapb.ImportSegmentInfo{
				10: {ImportedRows: 50},
			},
			ctx:    ctx,
			cancel: cancel,
		}
		manager.Add(task)
		res := manager.Get(task.GetTaskID())
		assert.Equal(t, task, res)

		reason := "mock reason"
		manager.Update(task, UpdateState(datapb.ImportTaskStateV2_Failed),
			UpdateReason(reason), UpdateSegmentInfo(&datapb.ImportSegmentInfo{
				SegmentID:    10,
				ImportedRows: 100,
			}))

		res = manager.Get(task.GetTaskID())
		assert.Equal(t, datapb.ImportTaskStateV2_Failed, res.GetState())
		assert.Equal(t, reason, res.GetReason())
		assert.Equal(t, int64(100), res.(*L0ImportTask).GetSegmentsInfo()[0].GetImportedRows())
	})
}

func TestUpdateSegmentInfoRefreshesStatsOnMerge(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	task := &ImportTask{
		ImportTaskV2: &datapb.ImportTaskV2{TaskID: 1},
		segmentsInfo: map[int64]*datapb.ImportSegmentInfo{},
		ctx:          ctx,
		cancel:       cancel,
	}

	// A segment fed by multiple import files: each NewImportSegmentInfo ships the
	// segment's cumulative Statistics (Publish() is cumulative per segment), so a
	// later file's snapshot supersedes the earlier one. The merge must refresh
	// Stats to the latest info, like ImportedRows — not freeze the first.
	UpdateSegmentInfo(&datapb.ImportSegmentInfo{
		SegmentID:    10,
		ImportedRows: 50,
		Stats:        &datapb.Statistics{InsertBinlogSize: 100, InsertBinlogCount: 1},
	})(task)
	UpdateSegmentInfo(&datapb.ImportSegmentInfo{
		SegmentID:    10,
		ImportedRows: 120,
		Stats:        &datapb.Statistics{InsertBinlogSize: 250, InsertBinlogCount: 3},
	})(task)

	got := task.segmentsInfo[10]
	assert.EqualValues(t, 120, got.GetImportedRows())
	assert.EqualValues(t, 250, got.GetStats().GetInsertBinlogSize(), "stats must reflect the latest cumulative snapshot")
	assert.EqualValues(t, 3, got.GetStats().GetInsertBinlogCount())
}
