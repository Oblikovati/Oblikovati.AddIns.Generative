// SPDX-License-Identifier: Apache-2.0

package gpu_test

import (
	"math"
	"os"
	"runtime"
	"testing"

	"oblikovati.org/generative/gpu"
)

func TestDeviceLifecycleSmokeAndValidationClean(t *testing.T) {
	dev, err := gpu.NewDevice(true)
	if err != nil {
		t.Fatalf("NewDevice(enableValidation=true): %v", err)
	}
	defer func() {
		if closeErr := dev.Close(); closeErr != nil {
			t.Errorf("Close: %v", closeErr)
		}
	}()

	info := dev.Info()
	if info.Name == "" {
		t.Fatal("expected non-empty Vulkan physical device name")
	}
	if !info.HasSubgroupArithmetic {
		t.Fatal("expected selected Vulkan 1.3 device to support subgroup arithmetic")
	}
	t.Logf("Vulkan 1.3 device=%q type=%d subgroupSize=%d validation=%v",
		info.Name, info.DeviceType, info.SubgroupSize, info.HasValidationLayer)
	if os.Getenv("CI") == "true" && runtime.GOOS == "linux" && !info.HasValidationLayer {
		t.Fatal("expected VK_LAYER_KHRONOS_validation active on Linux CI")
	}

	const n = 1000
	a := make([]float32, n)
	b := make([]float32, n)
	const alpha = float32(2.25)
	var wantSum float64
	for i := range n {
		a[i] = float32((i%17)-8) * 0.5
		b[i] = float32(i%11) * 0.25
		want := alpha*a[i] + b[i]
		wantSum += float64(want)
	}

	got, gotSum, err := dev.RunSmokeSaxpyReduce(alpha, a, b)
	if err != nil {
		t.Fatalf("RunSmokeSaxpyReduce: %v", err)
	}
	for i := range n {
		want := alpha*a[i] + b[i]
		if math.Abs(float64(got[i]-want)) > 1e-5 {
			t.Fatalf("element %d mismatch: got %v, want %v", i, got[i], want)
		}
	}
	if math.Abs(gotSum-wantSum) > 1e-3 {
		t.Fatalf("subgroup reduction sum mismatch: got %.6f, want %.6f", gotSum, wantSum)
	}

	// Verify SSBO pool reuse and time-sliced batching across multiple iterations.
	for iter := range 4 {
		_, iterSum, iterErr := dev.RunSmokeSaxpyReduce(alpha, a, b)
		if iterErr != nil {
			t.Fatalf("iter %d RunSmokeSaxpyReduce: %v", iter, iterErr)
		}
		if math.Abs(iterSum-wantSum) > 1e-3 {
			t.Fatalf("iter %d sum mismatch: got %.6f, want %.6f", iter, iterSum, wantSum)
		}
	}

	if errs := dev.ValidationErrors(); errs != 0 {
		t.Fatalf("expected 0 Khronos validation errors/warnings, got %d", errs)
	}
}

func TestBufferZeroAndErrorPaths(t *testing.T) {
	dev, err := gpu.NewDevice(true)
	if err != nil {
		t.Fatalf("NewDevice: %v", err)
	}
	if _, err := dev.AllocBuffer(-1); err == nil {
		t.Fatal("expected error on negative buffer size")
	}
	buf, err := dev.AllocBuffer(64)
	if err != nil {
		t.Fatalf("AllocBuffer(64): %v", err)
	}
	if err := dev.UploadUint32(buf, []uint32{1, 2, 3, 4}); err != nil {
		t.Fatalf("UploadUint32: %v", err)
	}
	if err := dev.ZeroBuffer(buf, 16); err != nil {
		t.Fatalf("ZeroBuffer: %v", err)
	}
	words := make([]uint32, 4)
	if err := dev.DownloadUint32(buf, words); err != nil {
		t.Fatalf("DownloadUint32: %v", err)
	}
	for i, w := range words {
		if w != 0 {
			t.Fatalf("word[%d]=%d after ZeroBuffer, want 0", i, w)
		}
	}
	ints := []int32{-7, 13, 42, -99}
	if err := dev.UploadInt32(buf, ints); err != nil {
		t.Fatalf("UploadInt32: %v", err)
	}
	gotInts := make([]int32, 4)
	if err := dev.DownloadInt32(buf, gotInts); err != nil {
		t.Fatalf("DownloadInt32: %v", err)
	}
	for i, want := range ints {
		if gotInts[i] != want {
			t.Fatalf("int32[%d]=%d, want %d", i, gotInts[i], want)
		}
	}
	// Empty slice / empty batch edge cases must succeed cleanly.
	if err := dev.UploadBytes(buf, nil); err != nil {
		t.Fatalf("UploadBytes(nil): %v", err)
	}
	if err := dev.DownloadBytes(buf, nil); err != nil {
		t.Fatalf("DownloadBytes(nil): %v", err)
	}
	if err := dev.UploadFloat32(buf, nil); err != nil {
		t.Fatalf("UploadFloat32(nil): %v", err)
	}
	if err := dev.DownloadFloat32(buf, nil); err != nil {
		t.Fatalf("DownloadFloat32(nil): %v", err)
	}
	if err := dev.UploadUint32(buf, nil); err != nil {
		t.Fatalf("UploadUint32(nil): %v", err)
	}
	if err := dev.DownloadUint32(buf, nil); err != nil {
		t.Fatalf("DownloadUint32(nil): %v", err)
	}
	if err := dev.UploadInt32(buf, nil); err != nil {
		t.Fatalf("UploadInt32(nil): %v", err)
	}
	if err := dev.DownloadInt32(buf, nil); err != nil {
		t.Fatalf("DownloadInt32(nil): %v", err)
	}
	if err := dev.SubmitBatch(nil, gpu.DefaultSliceDispatches); err != nil {
		t.Fatalf("SubmitBatch(nil): %v", err)
	}
	if _, err := dev.CreatePipeline(1, 0, []byte{1, 2, 3}); err == nil {
		t.Fatal("expected error for non-word-aligned SPIR-V")
	}
	if _, _, err := dev.RunSmokeSaxpyReduce(1.0, nil, nil); err == nil {
		t.Fatal("expected error for empty RunSmokeSaxpyReduce slices")
	}
	if err := dev.FreeBuffer(buf); err != nil {
		t.Fatalf("FreeBuffer: %v", err)
	}
	if errs := dev.ValidationErrors(); errs != 0 {
		t.Fatalf("validation errors=%d, want 0", errs)
	}
	if err := dev.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	// Post-close operations must fail cleanly without panic.
	if _, err := dev.AllocBuffer(16); err == nil {
		t.Fatal("expected error on closed Device AllocBuffer")
	}
	if err := dev.ZeroBuffer(buf, 16); err == nil {
		t.Fatal("expected error on closed Device ZeroBuffer")
	}
	if err := dev.UploadBytes(buf, []byte{1, 2, 3, 4}); err == nil {
		t.Fatal("expected error on closed Device UploadBytes")
	}
	if err := dev.DownloadBytes(buf, make([]byte, 4)); err == nil {
		t.Fatal("expected error on closed Device DownloadBytes")
	}
	if _, err := dev.CreatePipeline(1, 0, []byte{1, 2, 3, 4}); err == nil {
		t.Fatal("expected error on closed Device CreatePipeline")
	}
	if err := dev.SubmitBatch([]gpu.DispatchOp{{Pipeline: 0}}, 1); err == nil {
		t.Fatal("expected error on closed Device SubmitBatch")
	}
	if err := dev.FreeBuffer(buf); err != nil {
		t.Fatalf("FreeBuffer after Close should be no-op, got %v", err)
	}
	if errs := dev.ValidationErrors(); errs != 0 {
		t.Fatalf("ValidationErrors after Close=%d, want 0", errs)
	}
}
