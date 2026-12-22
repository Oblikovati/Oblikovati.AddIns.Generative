// SPDX-License-Identifier: Apache-2.0

package report

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"os"
)

// ShrinkPNG reads a picture and returns it as a PNG that is not wider than width. A viewport
// capture has the size of the screen, and a report holds one picture per outcome.
//
//	content, err := report.ShrinkPNG("/tmp/capture.png", 480)
func ShrinkPNG(path string, width int) ([]byte, error) {
	raw, err := os.ReadFile(path) //nolint:gosec // the engine makes the path in its own folder
	if err != nil {
		return nil, fmt.Errorf("report: read picture: %w", err)
	}
	img, err := png.Decode(bytes.NewReader(raw))
	if err != nil {
		return nil, fmt.Errorf("report: decode picture %q: %w", path, err)
	}
	var out bytes.Buffer
	if err := png.Encode(&out, shrink(img, width)); err != nil {
		return nil, fmt.Errorf("report: encode picture %q: %w", path, err)
	}
	return out.Bytes(), nil
}

// shrink averages whole blocks of pixels, so thin edges stay visible.
func shrink(img image.Image, width int) image.Image {
	size := img.Bounds().Size()
	block := (size.X + width - 1) / width
	if block <= 1 {
		return img
	}
	out := image.NewNRGBA(image.Rect(0, 0, size.X/block, size.Y/block))
	for y := range out.Rect.Dy() {
		for x := range out.Rect.Dx() {
			out.Set(x, y, blockMean(img, img.Bounds().Min.Add(image.Pt(x*block, y*block)), block))
		}
	}
	return out
}

func blockMean(img image.Image, at image.Point, block int) color.Color {
	var sum [4]uint32
	for dy := range block {
		for dx := range block {
			r, g, b, a := img.At(at.X+dx, at.Y+dy).RGBA()
			for i, v := range [4]uint32{r, g, b, a} {
				sum[i] += v >> 8
			}
		}
	}
	n := uint32(block * block)
	return color.RGBA{R: uint8(sum[0] / n), G: uint8(sum[1] / n), B: uint8(sum[2] / n), A: uint8(sum[3] / n)}
}
