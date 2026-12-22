// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"path/filepath"
	"strings"

	"oblikovati.org/generative/generative/voxel"
)

// MeshFormat is a file format for slicers and mesh tools. All formats use mm.
type MeshFormat string

const (
	// FormatSTL is binary STL.
	FormatSTL MeshFormat = "STL"
	// FormatSTLText is ASCII STL.
	FormatSTLText MeshFormat = "STL (text)"
	// FormatOBJ is Wavefront OBJ. It keeps the quads and the shared vertices.
	FormatOBJ MeshFormat = "OBJ"
)

// MeshFormats returns all formats in the order of the user interface.
//
//	options := brep.MeshFormats()
func MeshFormats() []MeshFormat { return []MeshFormat{FormatSTL, FormatSTLText, FormatOBJ} }

// FormatForPath selects the format from the file name. An STL file is binary.
//
//	format, err := brep.FormatForPath("/tmp/bracket.obj")
func FormatForPath(path string) (MeshFormat, error) {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".stl":
		return FormatSTL, nil
	case ".obj":
		return FormatOBJ, nil
	}
	return "", fmt.Errorf("brep: mesh file %q (expected the extension .stl or .obj)", path)
}

// WriteMesh writes the surface in mm. It refuses a surface that is not closed, because a
// slicer would repair it in an unknown way.
//
//	err := brep.WriteMesh(file, mesh, brep.FormatSTL, "Outcome 3")
func WriteMesh(w io.Writer, m *QuadMesh, format MeshFormat, name string) error {
	if r := Inspect(m); !r.ClosedManifold() {
		return fmt.Errorf("brep: mesh %q is not closed: %+v (expected a closed 2-manifold)", name, r)
	}
	out := bufio.NewWriter(w)
	name = strings.Join(strings.Fields(name), " ")
	switch format {
	case FormatSTL:
		m.writeBinarySTL(out, name)
	case FormatSTLText:
		m.writeTextSTL(out, name)
	case FormatOBJ:
		m.writeOBJ(out, name)
	default:
		return fmt.Errorf("brep: mesh format %q (expected one of %v)", format, MeshFormats())
	}
	// bufio keeps the first write error until here.
	if err := out.Flush(); err != nil {
		return fmt.Errorf("brep: write mesh %q as %s: %w", name, format, err)
	}
	return nil
}

func (m *QuadMesh) writeBinarySTL(w *bufio.Writer, name string) {
	// A header that starts with "solid" makes many readers expect text.
	header := make([]byte, 80)
	copy(header, "mm; "+name)
	_, _ = w.Write(header)
	tris := m.Triangles()
	word := func(v uint32) { _, _ = w.Write(binary.LittleEndian.AppendUint32(nil, v)) }
	word(uint32(len(tris)))
	for _, t := range tris {
		for _, v := range [4][3]float64{voxel.Normalize3(m.triangleNormal(t)), m.Vertices[t[0]], m.Vertices[t[1]], m.Vertices[t[2]]} {
			for _, x := range v {
				word(math.Float32bits(float32(x)))
			}
		}
		_, _ = w.Write([]byte{0, 0})
	}
}

func (m *QuadMesh) writeTextSTL(w *bufio.Writer, name string) {
	_, _ = fmt.Fprintf(w, "solid %s\n", name)
	for _, t := range m.Triangles() {
		n := voxel.Normalize3(m.triangleNormal(t))
		_, _ = fmt.Fprintf(w, "facet normal %g %g %g\n outer loop\n", n[0], n[1], n[2])
		for _, v := range t {
			p := m.Vertices[v]
			_, _ = fmt.Fprintf(w, "  vertex %.9g %.9g %.9g\n", p[0], p[1], p[2])
		}
		_, _ = fmt.Fprint(w, " endloop\nendfacet\n")
	}
	_, _ = fmt.Fprintf(w, "endsolid %s\n", name)
}

func (m *QuadMesh) writeOBJ(w *bufio.Writer, name string) {
	_, _ = fmt.Fprintf(w, "# unit: mm\no %s\n", name)
	for _, p := range m.Vertices {
		_, _ = fmt.Fprintf(w, "v %.9g %.9g %.9g\n", p[0], p[1], p[2])
	}
	for _, q := range m.Quads {
		_, _ = fmt.Fprintf(w, "f %d %d %d %d\n", q[0]+1, q[1]+1, q[2]+1, q[3]+1)
	}
}
