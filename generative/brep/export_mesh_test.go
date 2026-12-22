// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"strings"
	"testing"
)

func TestWholePartJoinsThePreservesAndKeepsTheHole(t *testing.T) {
	d := bracketDesign(t, bracketStrut())
	whole, err := d.ExtractWhole()
	if err != nil {
		t.Fatal(err)
	}
	r := Inspect(whole)
	if !r.ClosedManifold() || r.Components != 1 || r.Genus() != 1 {
		t.Fatalf("%+v (expected one closed part with one hole)", r)
	}
	// tube + box + the free part of the strut between x = -8 and x = 12
	want := math.Pi*(36-9)*8 + 6*10*8 + math.Pi*2.8*2.8*20
	if v := whole.VolumeMM3(); math.Abs(v-want) > 0.05*want {
		t.Fatalf("volume %g (expected about %g)", v, want)
	}
	nearest := math.Inf(1)
	for _, v := range whole.Vertices {
		if math.Abs(v[2]) < 3 {
			nearest = min(nearest, math.Hypot(v[0]+14, v[1]))
		}
	}
	if math.Abs(nearest-3) > 0.1 {
		t.Fatalf("hole radius %g (expected 3)", nearest)
	}
	if _, err := (DesignSolid{Level: 0.4}).ExtractWhole(); err == nil {
		t.Fatal("expected an error without a snapshot")
	}
}

func TestBinarySTL(t *testing.T) {
	var out bytes.Buffer
	if err := WriteMesh(&out, cubeCage(), FormatSTL, "Outcome 1"); err != nil {
		t.Fatal(err)
	}
	raw := out.Bytes()
	if n := binary.LittleEndian.Uint32(raw[80:]); n != 12 || len(raw) != 84+12*50 || bytes.HasPrefix(raw, []byte("solid")) {
		t.Fatalf("%d triangles, %d bytes (expected 12 and 684, and no text header)", n, len(raw))
	}
	volume := 0.0
	for i := range 12 {
		var f [12]float32
		if err := binary.Read(bytes.NewReader(raw[84+50*i:]), binary.LittleEndian, &f); err != nil {
			t.Fatal(err)
		}
		// Every face of the cube is 2 mm from the center.
		if d := f[0]*f[3] + f[1]*f[4] + f[2]*f[5]; math.Abs(float64(d)-2) > 1e-6 {
			t.Fatalf("facet %d has the plane distance %g (expected 2, outward)", i, d)
		}
		volume += float64(f[3]*(f[7]*f[11]-f[8]*f[10])-f[4]*(f[6]*f[11]-f[8]*f[9])+f[5]*(f[6]*f[10]-f[7]*f[9])) / 6
	}
	if math.Abs(volume-64) > 1e-4 {
		t.Fatalf("volume %g mm³ (expected 64)", volume)
	}
}

func TestTextFormats(t *testing.T) {
	for format, want := range map[MeshFormat]map[string]int{
		FormatSTLText: {"solid Outcome 1\n": 2, "facet normal": 12, "vertex": 36, "endsolid": 1},
		FormatOBJ:     {"\nv ": 8, "\nf ": 6, "mm": 1},
	} {
		var out strings.Builder
		if err := WriteMesh(&out, cubeCage(), format, "Outcome\n1"); err != nil {
			t.Fatal(err)
		}
		for text, n := range want {
			if got := strings.Count(out.String(), text); got != n {
				t.Errorf("%s: %d times %q (expected %d)", format, got, text, n)
			}
		}
	}
}

// fullDisk is a writer that always fails.
type fullDisk struct{}

func (fullDisk) Write([]byte) (int, error) { return 0, errors.New("no space left") }

func TestWriteMeshRefusesBadInput(t *testing.T) {
	open := cubeCage()
	open.Quads = open.Quads[1:]
	var out bytes.Buffer
	if err := WriteMesh(&out, open, FormatSTL, "x"); err == nil || out.Len() > 0 {
		t.Fatalf("%v, %d bytes (expected an error and no output)", err, out.Len())
	}
	if err := WriteMesh(&out, cubeCage(), "STEP", "x"); err == nil {
		t.Fatal("expected an error for an unknown format")
	}
	if err := WriteMesh(fullDisk{}, cubeCage(), FormatOBJ, "x"); err == nil {
		t.Fatal("expected the write error")
	}
}

func TestFormatForPath(t *testing.T) {
	for path, want := range map[string]MeshFormat{"/a/b.STL": FormatSTL, "c.obj": FormatOBJ} {
		if got, err := FormatForPath(path); err != nil || got != want {
			t.Fatalf("%s: %q, %v (expected %q)", path, got, err, want)
		}
	}
	if _, err := FormatForPath("part.step"); err == nil {
		t.Fatal("expected an error for .step")
	}
}
