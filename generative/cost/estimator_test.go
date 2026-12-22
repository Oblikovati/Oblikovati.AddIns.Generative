// SPDX-License-Identifier: Apache-2.0

package cost_test

import (
	"math"
	"strings"
	"testing"

	"oblikovati.org/generative/generative/cost"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/voxel"
)

var alloy = model.MaterialCandidate{ID: "AL", DensityKgM3: 2700, CostPerKgUSD: 10}

func boxSurface(lo, hi [3]float64) preview.Mesh {
	box := voxel.BuildBoxMesh("B", model.RoleStartingShape, lo, hi)
	var m preview.Mesh
	for _, v := range box.Vertices {
		for d := range 3 {
			m.CoordsCM = append(m.CoordsCM, v[d]/voxel.CMToMM)
		}
	}
	for _, tri := range box.Tris {
		m.Indices = append(m.Indices, tri.V[0], tri.V[1], tri.V[2])
	}
	return m
}

func joined(a, b preview.Mesh) preview.Mesh {
	n := len(a.CoordsCM) / 3
	out := preview.Mesh{CoordsCM: append(append([]float64(nil), a.CoordsCM...), b.CoordsCM...), Indices: append([]int(nil), a.Indices...)}
	for _, i := range b.Indices {
		out.Indices = append(out.Indices, n+i)
	}
	return out
}

func near(got, want float64) bool { return math.Abs(got-want) <= 1e-6*math.Max(math.Abs(want), 1) }

func TestMeasureGivesVolumeAreaWallsAndSupport(t *testing.T) {
	// a block on the plate and a 10 x 10 plate that floats 20 mm above it
	mesh := joined(boxSurface([3]float64{0, 0, 0}, [3]float64{10, 20, 30}), boxSurface([3]float64{20, 0, 20}, [3]float64{30, 10, 25}))
	s := cost.Measure(mesh, 2, 1, 45)
	if !near(s.VolumeMM3, 6500) || !near(s.SurfaceMM2, 2200+400) || !near(s.WallMM2, 1800+200) || !near(s.SupportMM3, 2000) {
		t.Fatalf("shape %+v (expected volume 6500, surface 2600, walls 2000, support 100 mm2 x 20 mm)", s)
	}
	if s.StockMM3() != 30*20*30 {
		t.Fatalf("stock %g (expected 18000)", s.StockMM3())
	}
	if down := cost.Measure(mesh, 2, -1, 45); !near(down.SupportMM3, 100*5) {
		t.Fatalf("support %g for the opposite build direction (expected 500)", down.SupportMM3)
	}
}

func estimate(t *testing.T, mesh preview.Mesh, spec model.ManufacturingSpec, change func(r *model.CostRates)) cost.Estimate {
	t.Helper()
	rates := model.DefaultCostRates()
	if change != nil {
		change(&rates)
	}
	e, err := cost.EstimatePart(mesh, spec, alloy, rates)
	if err != nil {
		t.Fatalf("EstimatePart(%s): %v", spec.Method, err)
	}
	sum := 0.0
	for _, it := range e.Items {
		sum += it.USD
	}
	if !near(sum, e.TotalUSD) || e.TotalUSD <= 0 {
		t.Fatalf("%s: total %g, items %g (expected equal and positive)", spec.Method, e.TotalUSD, sum)
	}
	return e
}

func TestEstimatesFollowTheirCostDrivers(t *testing.T) {
	small, tall := boxSurface([3]float64{}, [3]float64{20, 20, 20}), boxSurface([3]float64{}, [3]float64{20, 20, 60})
	for _, m := range model.AllMethods() {
		spec := model.ManufacturingSpec{Method: m}
		if a, b := estimate(t, small, spec, nil), estimate(t, tall, spec, nil); b.TotalUSD <= a.TotalUSD {
			t.Errorf("%s: a part with 3 times the volume costs %.2f, the small one %.2f (expected more)", m, b.TotalUSD, a.TotalUSD)
		}
	}
	die := model.ManufacturingSpec{Method: model.MethodDieCasting}
	one := estimate(t, small, die, func(r *model.CostRates) { r.BatchQuantity = 1 })
	many := estimate(t, small, die, func(r *model.CostRates) { r.BatchQuantity = 1000 })
	if ratio := one.Items[0].USD / many.Items[0].USD; !near(ratio, 1000) {
		t.Errorf("die share ratio %g (expected 1000)", ratio)
	}
	ell := joined(small, boxSurface([3]float64{40, 0, 0}, [3]float64{60, 20, 20}))
	three := estimate(t, ell, model.ManufacturingSpec{Method: model.MethodMilling}, nil)
	five := estimate(t, ell, model.ManufacturingSpec{Method: model.MethodMilling, MillingAxes: 5}, nil)
	if !strings.Contains(three.Items[2].Label, "(6)") || !strings.Contains(five.Items[2].Label, "(1)") || five.Items[1].USD <= three.Items[1].USD {
		t.Errorf("3-axis %+v, 5-axis %+v (expected 6 setups, and 1 setup at a higher rate)", three, five)
	}
}

func TestEstimatePartRejectsInvalidInput(t *testing.T) {
	box, rates := boxSurface([3]float64{}, [3]float64{1, 1, 1}), model.DefaultCostRates()
	if _, err := cost.EstimatePart(preview.Mesh{}, model.ManufacturingSpec{Method: model.MethodMilling}, alloy, rates); err == nil {
		t.Error("accepted an empty mesh (expected an error)")
	}
	if _, err := cost.EstimatePart(box, model.ManufacturingSpec{Method: "forging"}, alloy, rates); err == nil || !strings.Contains(err.Error(), "forging") {
		t.Errorf("err = %v (expected the unknown method)", err)
	}
}
