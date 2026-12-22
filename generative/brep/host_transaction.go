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

// untilExecuted repeats a call that must reach the host. A transaction that stays open would
// take all later edits of the user.
func untilExecuted(call func() error) (err error) {
	for range busyAttempts {
		if err = call(); err == nil || !strings.Contains(err.Error(), notExecuted) {
			return err
		}
	}
	return err
}

// inTransaction makes one undo step of all calls in run. An error removes their effect.
func inTransaction(c *client.Client, label string, run func() error) error {
	if _, err := c.Transactions().Begin(label); err != nil {
		return fmt.Errorf("brep: begin transaction %q: %w", label, err)
	}
	if err := run(); err != nil {
		return errors.Join(err, untilExecuted(func() error {
			_, abortErr := c.Transactions().Abort()
			return abortErr
		}))
	}
	return untilExecuted(func() error {
		_, err := c.Transactions().End()
		return err
	})
}
