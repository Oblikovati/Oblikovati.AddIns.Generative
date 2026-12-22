// SPDX-License-Identifier: Apache-2.0

package voxel

import (
	"runtime"
	"sync"
)

// minParallelChunk is the smallest range that repays starting a goroutine.
const minParallelChunk = 256

// ForEachChunk splits [0, n) over the processors and waits for all parts. The work must
// write only to its own range; the result is then the same for any number of processors.
//
//	voxel.ForEachChunk(len(out), func(lo, hi int) { fill(out[lo:hi]) })
func ForEachChunk(n int, work func(lo, hi int)) {
	workers := min(runtime.GOMAXPROCS(0), n/minParallelChunk)
	if workers < 2 {
		work(0, n)
		return
	}
	var wg sync.WaitGroup
	for w := range workers {
		wg.Go(func() { work(w*n/workers, (w+1)*n/workers) })
	}
	wg.Wait()
}
