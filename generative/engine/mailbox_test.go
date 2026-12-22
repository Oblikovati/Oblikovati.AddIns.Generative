// SPDX-License-Identifier: Apache-2.0

package engine

import (
	"sync/atomic"
	"testing"
	"time"
)

func TestMailboxNeverBlocksThePoster(t *testing.T) {
	box := newMailbox()
	order := []int{}
	for i := range 1000 { // no reader: a channel with a limit would stop here
		box.post(func() { order = append(order, i) })
	}
	box.close()
	if box.post(func() {}) {
		t.Error("a closed mailbox accepted a task")
	}
	for task := box.next(); task != nil; task = box.next() {
		task()
	}
	if len(order) != 1000 || order[0] != 0 || order[999] != 999 {
		t.Errorf("%d tasks ran (expected 1000 in the order of the posts)", len(order))
	}
}

func TestMailboxWakesTheReader(t *testing.T) {
	box, got := newMailbox(), make(chan bool, 1)
	go func() { got <- box.next() != nil }()
	box.post(func() {})
	select {
	case ok := <-got:
		if !ok {
			t.Error("the reader received no task")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the reader did not wake up")
	}
}

func TestCoalescerMergesRequests(t *testing.T) {
	box := newMailbox()
	var runs atomic.Int32
	c := &coalescer{interval: 10 * time.Millisecond, box: box, run: func() { runs.Add(1) }}
	for range 100 {
		c.request()
	}
	box.next()()
	c.request() // a request after the run must not be lost
	box.next()()
	if runs.Load() != 2 {
		t.Errorf("%d runs for 100 requests and one later request (expected 2)", runs.Load())
	}
}
