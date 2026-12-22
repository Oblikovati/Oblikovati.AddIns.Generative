// SPDX-License-Identifier: Apache-2.0

package outcome

import (
	"image"
	"image/color"
	"math"

	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/voxel"
)

// Thumbnail is a small shaded view of a surface. Shade is 0 for the background and up to 1
// for a facet that faces the light, row by row from the top.
type Thumbnail struct {
	Width, Height int
	Shade         []float32
}

// The view directions of an isometric camera: screen right, screen up, and to the viewer.
var (
	viewRight = [3]float64{math.Sqrt2 / 2, math.Sqrt2 / 2, 0}
	viewUp    = [3]float64{-0.4082482904638631, 0.4082482904638631, 0.816496580927726}
	viewEye   = [3]float64{0.5773502691896258, -0.5773502691896258, 0.5773502691896258}
	viewLight = [3]float64{0.3, -0.45, 0.84}
)

// RenderThumbnail draws the surface with a depth buffer. The Explore panel and the report
// need one picture per outcome, and the viewport can show only one outcome at a time.
//
//	thumb := outcome.RenderThumbnail(cp.Surface, 96, 72)
func RenderThumbnail(mesh preview.Mesh, width, height int) Thumbnail {
	thumb := Thumbnail{Width: width, Height: height, Shade: make([]float32, width*height)}
	if len(mesh.Indices) == 0 {
		return thumb
	}
	points := projectToScreen(mesh, float64(width), float64(height))
	depth := make([]float64, width*height)
	for i := range depth {
		depth[i] = math.Inf(-1)
	}
	for i := 0; i+2 < len(mesh.Indices); i += 3 {
		a, b, c := mesh.Indices[i], mesh.Indices[i+1], mesh.Indices[i+2]
		thumb.fill([3][3]float64{points[a], points[b], points[c]}, facetShade(mesh, a, b, c), depth)
	}
	return thumb
}

func projectToScreen(mesh preview.Mesh, width, height float64) [][3]float64 {
	points := make([][3]float64, len(mesh.CoordsCM)/3)
	lo, hi := [2]float64{math.Inf(1), math.Inf(1)}, [2]float64{math.Inf(-1), math.Inf(-1)}
	for v := range points {
		p := vertex(mesh, v)
		points[v] = [3]float64{voxel.Dot3(p, viewRight), -voxel.Dot3(p, viewUp), voxel.Dot3(p, viewEye)}
		for d := range 2 {
			lo[d], hi[d] = min(lo[d], points[v][d]), max(hi[d], points[v][d])
		}
	}
	scale := 0.92 * min(width/max(hi[0]-lo[0], 1e-9), height/max(hi[1]-lo[1], 1e-9))
	for v := range points {
		points[v][0] = width/2 + scale*(points[v][0]-(lo[0]+hi[0])/2)
		points[v][1] = height/2 + scale*(points[v][1]-(lo[1]+hi[1])/2)
	}
	return points
}

func facetShade(mesh preview.Mesh, ia, ib, ic int) float32 {
	a, b, c := vertex(mesh, ia), vertex(mesh, ib), vertex(mesh, ic)
	n := voxel.Cross3Vec(voxel.Sub3(b, a), voxel.Sub3(c, a))
	length := voxel.Norm3(n)
	if length == 0 {
		return 0.25
	}
	return float32(0.25 + 0.75*max(voxel.Dot3(n, viewLight)/length, 0))
}

// fill rasterizes one triangle with barycentric coordinates.
func (t *Thumbnail) fill(tri [3][3]float64, shade float32, depth []float64) {
	a, b, c := tri[0], tri[1], tri[2]
	area := (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
	if area == 0 {
		return
	}
	x0, x1 := clampPixel(min(a[0], b[0], c[0]), t.Width), clampPixel(max(a[0], b[0], c[0])+1, t.Width)
	y0, y1 := clampPixel(min(a[1], b[1], c[1]), t.Height), clampPixel(max(a[1], b[1], c[1])+1, t.Height)
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			px, py := float64(x)+0.5, float64(y)+0.5
			wb := ((px-a[0])*(c[1]-a[1]) - (py-a[1])*(c[0]-a[0])) / area
			wc := ((b[0]-a[0])*(py-a[1]) - (b[1]-a[1])*(px-a[0])) / area
			z := a[2] + wb*(b[2]-a[2]) + wc*(c[2]-a[2])
			if i := y*t.Width + x; wb >= 0 && wc >= 0 && wb+wc <= 1 && z > depth[i] {
				depth[i], t.Shade[i] = z, shade
			}
		}
	}
}

func clampPixel(v float64, size int) int { return min(max(int(v), 0), size) }

// Image converts the thumbnail to a picture with a transparent background.
//
//	err := png.Encode(w, thumb.Image())
func (t Thumbnail) Image() image.Image {
	img := image.NewNRGBA(image.Rect(0, 0, t.Width, t.Height))
	for i, s := range t.Shade {
		if s > 0 {
			img.SetNRGBA(i%t.Width, i/t.Width, color.NRGBA{R: uint8(90 * s), G: uint8(150 * s), B: uint8(225 * s), A: 255})
		}
	}
	return img
}

func vertex(mesh preview.Mesh, v int) [3]float64 {
	return [3]float64{mesh.CoordsCM[3*v], mesh.CoordsCM[3*v+1], mesh.CoordsCM[3*v+2]}
}
