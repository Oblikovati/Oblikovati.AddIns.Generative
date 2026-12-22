// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"oblikovati.org/api/client"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/brep/breptest"
)

func countCalls(log []string, method string) int {
	return len(log) - len(slices.DeleteFunc(slices.Clone(log), func(m string) bool { return m == method }))
}

func TestABusyHostStillGetsTheEndOfTheTransaction(t *testing.T) {
	h := breptest.NewHost(t)
	h.Busy = map[string]int{wire.MethodTransactionEnd: 3, wire.MethodTransactionAbort: 2}
	if err := inTransaction(client.New(PatientCaller{Host: h}), "test", func() error { return nil }); err != nil {
		t.Fatal(err)
	}
	if n := countCalls(h.Log, wire.MethodTransactionEnd); n != 4 {
		t.Fatalf("%d end calls (expected 4)", n)
	}
	cause := errors.New("no plate")
	if err := inTransaction(client.New(PatientCaller{Host: h}), "test", func() error { return cause }); !errors.Is(err, cause) || strings.Contains(err.Error(), notExecuted) {
		t.Fatalf("error %v (expected only the cause)", err)
	}
	if n := countCalls(h.Log, wire.MethodTransactionAbort); n != 3 {
		t.Fatalf("%d abort calls (expected 3)", n)
	}
}

func TestADeadHostGivesAnError(t *testing.T) {
	h := breptest.NewHost(t)
	h.Busy = map[string]int{wire.MethodTransactionEnd: 1000}
	if err := inTransaction(client.New(PatientCaller{Host: h}), "test", func() error { return nil }); err == nil {
		t.Fatal("no error (expected the answer of the host)")
	}
	if n := countCalls(h.Log, wire.MethodTransactionEnd); n != busyAttempts {
		t.Fatalf("%d calls (expected %d)", n, busyAttempts)
	}
}
