// SPDX-License-Identifier: Apache-2.0

package gpu

// cachedPipeline compiles spv on first use and returns the same handle for every
// later request with the same shader name. Studies that never enable a limit or
// a manufacturing method therefore never pay for its shader (#11..#15).
func (d *Device) cachedPipeline(name string, bindings, pushBytes int, spv []byte) (PipelineHandle, error) {
	d.pipeMu.Lock()
	defer d.pipeMu.Unlock()
	if h, ok := d.named[name]; ok {
		return h, nil
	}
	h, err := d.CreatePipeline(bindings, pushBytes, spv)
	if err != nil {
		return -1, err
	}
	if d.named == nil {
		d.named = make(map[string]PipelineHandle)
	}
	d.named[name] = h
	return h, nil
}

// f32Upload pairs one SSBO with the host values it receives.
type f32Upload struct {
	buf  BufferHandle
	vals []float32
}

func (d *Device) uploadFloat32Set(set []f32Upload) error {
	for _, u := range set {
		if err := d.UploadFloat32(u.buf, u.vals); err != nil {
			return err
		}
	}
	return nil
}
