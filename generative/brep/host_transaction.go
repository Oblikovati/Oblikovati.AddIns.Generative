// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"errors"
	"fmt"
	"strings"

	"oblikovati.org/api/client"
)

const (
	// notExecuted is in the answer of a host that was busy too long, for example with the
	// display of a new body. The host did not start the call, so a repeat is safe.
	notExecuted = "cancelled before execution"
	// busyAttempts at the 10 s limit of the host gives it two minutes.
	busyAttempts = 12
)

// PatientCaller repeats a call that a busy host cancelled before it started. A promotion has
// many calls, and one lost call would lose the result. A call that failed for another reason
// is not repeated, because the host can have done a part of it.
//
//	cli := client.New(brep.PatientCaller{Host: host})
type PatientCaller struct{ Host client.Caller }

// Call implements client.Caller.
//
//	raw, err := caller.Call(wire.MethodBodyList, nil)
func (p PatientCaller) Call(method string, req []byte) (raw []byte, err error) {
	for range busyAttempts {
		if raw, err = p.Host.Call(method, req); err == nil || !strings.Contains(err.Error(), notExecuted) {
			return raw, err
		}
	}
	return raw, err
}

// inTransaction makes one undo step of all calls in run. An error removes their effect.
func inTransaction(c *client.Client, label string, run func() error) error {
	if _, err := c.Transactions().Begin(label); err != nil {
		return fmt.Errorf("brep: begin transaction %q: %w", label, err)
	}
	if err := run(); err != nil {
		_, abortErr := c.Transactions().Abort()
		return errors.Join(err, abortErr)
	}
	_, err := c.Transactions().End()
	return err
}
