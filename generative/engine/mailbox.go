// SPDX-License-Identifier: Apache-2.0

package engine

import (
	"sync"
	"time"
)

// mailbox is an unbounded queue of tasks for the engine goroutine. The host calls Notify on
// its own thread, so a post never waits: a queue with a limit would stop the host while a
// long task runs, and that task could itself wait for the host.
type mailbox struct {
	mu     sync.Mutex
	filled *sync.Cond
	tasks  []func()
	closed bool
}

func newMailbox() *mailbox {
	m := &mailbox{}
	m.filled = sync.NewCond(&m.mu)
	return m
}

// post adds a task and reports whether the mailbox was open.
func (m *mailbox) post(task func()) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return false
	}
	m.tasks = append(m.tasks, task)
	m.filled.Signal()
	return true
}

// next waits for a task. It returns nil when the mailbox is closed and empty.
func (m *mailbox) next() func() {
	m.mu.Lock()
	defer m.mu.Unlock()
	for len(m.tasks) == 0 && !m.closed {
		m.filled.Wait()
	}
	if len(m.tasks) == 0 {
		return nil
	}
	task := m.tasks[0]
	m.tasks[0] = nil
	m.tasks = m.tasks[1:]
	return task
}

func (m *mailbox) close() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.closed = true
	m.filled.Broadcast()
}

// refreshInterval limits panel updates during a computation. Four workers report about 100
// steps per second, which the user cannot read and the host must not draw.
const refreshInterval = 200 * time.Millisecond

// coalescer merges many requests into one task per interval.
type coalescer struct {
	mu       sync.Mutex
	pending  bool
	interval time.Duration
	box      *mailbox
	run      func()
}

// request returns immediately. The task runs on the engine goroutine after the interval.
func (c *coalescer) request() {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.pending {
		return
	}
	c.pending = true
	time.AfterFunc(c.interval, func() { c.box.post(c.fire) })
}

func (c *coalescer) fire() {
	c.mu.Lock()
	c.pending = false // a change during run must cause one more run
	c.mu.Unlock()
	c.run()
}
