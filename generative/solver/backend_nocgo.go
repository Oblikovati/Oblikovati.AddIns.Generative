// SPDX-License-Identifier: Apache-2.0

//go:build !cgo || js

package solver

func defaultGPUProvider() Provider {
	return nil
}
