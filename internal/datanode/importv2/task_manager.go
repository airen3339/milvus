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
	"sync"
	"time"

	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
)

const terminalTaskRetention = 24 * time.Hour

type TaskManager interface {
	Add(task Task)
	Update(task Task, actions ...UpdateAction)
	UpdateIfState(task Task, expected datapb.ImportTaskStateV2, actions ...UpdateAction) bool
	Get(taskID int64) Task
	GetBy(filters ...TaskFilter) []Task
	Remove(taskID int64)
	Sweep()
}

type taskManager struct {
	mu sync.RWMutex // guards tasks, owners and terminalAt

	tasks      map[int64]Task
	owners     map[int64]Task
	terminalAt map[int64]time.Time
	retention  time.Duration
	now        func() time.Time
}

func NewTaskManager() TaskManager {
	return newTaskManager(terminalTaskRetention, time.Now)
}

func newTaskManager(retention time.Duration, now func() time.Time) *taskManager {
	return &taskManager{
		tasks:      make(map[int64]Task),
		owners:     make(map[int64]Task),
		terminalAt: make(map[int64]time.Time),
		retention:  retention,
		now:        now,
	}
}

func isTerminalTaskState(state datapb.ImportTaskStateV2) bool {
	switch state {
	case datapb.ImportTaskStateV2_Completed,
		datapb.ImportTaskStateV2_Failed,
		datapb.ImportTaskStateV2_Retry:
		return true
	default:
		return false
	}
}

// Sweep bounds worker-side task/result retention when the coordinator's
// best-effort Drop RPC is lost or races ahead of Create. The import scheduler
// invokes it explicitly; RPC-facing Add/Update/Get/GetBy methods remain
// in-memory-only and never inherit slow object-storage cleanup.
func (m *taskManager) Sweep() {
	if m.retention <= 0 {
		return
	}

	now := m.now()
	type expiredTask struct {
		taskID   int64
		owner    Task
		snapshot Task
		age      time.Duration
	}
	expired := make([]expiredTask, 0)
	m.mu.Lock()
	for taskID, terminalAt := range m.terminalAt {
		age := now.Sub(terminalAt)
		if age < m.retention {
			continue
		}
		owner, owned := m.owners[taskID]
		snapshot, exists := m.tasks[taskID]
		if owned && exists {
			expired = append(expired, expiredTask{
				taskID:   taskID,
				owner:    owner,
				snapshot: snapshot,
				age:      age,
			})
		}
	}
	m.mu.Unlock()

	// Reclaims the in-memory record only. The objects an abandoned attempt wrote
	// are deliberately left to DataCoord's garbage collector: copy targets are a
	// pure function of the target segment ID, so those keys are shared with
	// whatever attempt replaced this one, and deleting them here would delete
	// live restored data. Nothing else reclaims this map, which is why the sweep
	// itself stays.
	for _, task := range expired {
		task.owner.Cancel()

		m.mu.Lock()
		ownerUnchanged := m.owners[task.taskID] == task.owner
		snapshotUnchanged := m.tasks[task.taskID] == task.snapshot
		if ownerUnchanged && snapshotUnchanged {
			delete(m.tasks, task.taskID)
			delete(m.owners, task.taskID)
			delete(m.terminalAt, task.taskID)
		}
		m.mu.Unlock()

		if ownerUnchanged && snapshotUnchanged {
			mlog.Info(context.TODO(), "reclaiming uncollected terminal import task",
				WrapLogFields(task.snapshot,
					mlog.String("state", task.snapshot.GetState().String()),
					mlog.Duration("age", task.age))...)
		}
	}
}

func (m *taskManager) Add(task Task) {
	m.mu.Lock()
	if owner, ok := m.owners[task.GetTaskID()]; ok {
		m.mu.Unlock()
		if owner != task {
			task.Cancel()
		}
		mlog.Warn(context.TODO(), "duplicated task", WrapLogFields(task)...)
		return
	}
	m.tasks[task.GetTaskID()] = task
	m.owners[task.GetTaskID()] = task
	if isTerminalTaskState(task.GetState()) {
		m.terminalAt[task.GetTaskID()] = m.now()
	}
	m.mu.Unlock()
}

// Update applies actions only while task is the currently registered attempt.
// A task ID may be reused after Drop; keeping the original task object as the
// owner fences late workers and scheduler finalizers from an older attempt.
func (m *taskManager) Update(task Task, actions ...UpdateAction) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.updateLocked(task, nil, actions...)
}

// UpdateIfState applies actions only while task is the registered attempt and
// its latest snapshot is still in expected.  The owner and state checks share
// the same critical section as the update, so a scheduler finalizer cannot
// overwrite a failure published by Execute or a replacement with the same ID.
func (m *taskManager) UpdateIfState(task Task, expected datapb.ImportTaskStateV2, actions ...UpdateAction) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.updateLocked(task, &expected, actions...)
}

func (m *taskManager) updateLocked(task Task, expected *datapb.ImportTaskStateV2, actions ...UpdateAction) bool {
	taskID := task.GetTaskID()
	owner, ok := m.owners[taskID]
	if !ok || owner != task {
		return false
	}
	current, ok := m.tasks[taskID]
	if !ok || expected != nil && current.GetState() != *expected {
		return false
	}

	updatedTask := current.Clone()
	for _, action := range actions {
		action(updatedTask)
	}
	m.tasks[taskID] = updatedTask
	if isTerminalTaskState(updatedTask.GetState()) {
		if _, tracked := m.terminalAt[taskID]; !tracked {
			m.terminalAt[taskID] = m.now()
		}
	} else {
		delete(m.terminalAt, taskID)
	}
	return true
}

func (m *taskManager) Get(taskID int64) Task {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.tasks[taskID]
}

func (m *taskManager) GetBy(filters ...TaskFilter) []Task {
	m.mu.RLock()
	defer m.mu.RUnlock()
	ret := make([]Task, 0)
OUTER:
	for _, task := range m.tasks {
		for _, f := range filters {
			if !f(task) {
				continue OUTER
			}
		}
		ret = append(ret, task)
	}
	return ret
}

func (m *taskManager) Remove(taskID int64) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if task, ok := m.tasks[taskID]; ok {
		if owner, owned := m.owners[taskID]; owned {
			owner.Cancel()
		} else {
			task.Cancel()
		}
	}
	delete(m.tasks, taskID)
	delete(m.owners, taskID)
	delete(m.terminalAt, taskID)
}
