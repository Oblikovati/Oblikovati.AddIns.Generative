// SPDX-License-Identifier: Apache-2.0

package solver

import (
	"errors"
	"math"
	"strings"
	"testing"

	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/solver/cpu"
)

// fakeDiagonalKernel is the pencil diag(a) x = theta diag(k) x with one fixed DOF and an
// exact preconditioner. Failing operators are selected with failOn.
type fakeDiagonalKernel struct {
	a, k   []float64
	failOn string
}

var errFakeKernel = errors.New("fake kernel failure")

func (f *fakeDiagonalKernel) Dim() int            { return len(f.a) }
func (f *fakeDiagonalKernel) Project(v []float64) { v[0] = 0 }
func (f *fakeDiagonalKernel) Close() error        { return nil }

func (f *fakeDiagonalKernel) apply(name string, scale func(i int) float64, x, y []float64) error {
	if f.failOn == name {
		return errFakeKernel
	}
	for i := range x {
		y[i] = scale(i) * x[i]
	}
	y[0] = 0
	return nil
}

func (f *fakeDiagonalKernel) ApplyStiffness(x, y []float64) error {
	return f.apply("K", func(i int) float64 { return f.k[i] }, x, y)
}

func (f *fakeDiagonalKernel) ApplyNodal(x, y []float64) error {
	return f.apply("A", func(i int) float64 { return f.a[i] }, x, y)
}

func (f *fakeDiagonalKernel) Precondition(r, z []float64) error {
	return f.apply("P", func(i int) float64 { return 1 / f.k[i] }, r, z)
}

func newFakeDiagonalKernel(n int) *fakeDiagonalKernel {
	f := &fakeDiagonalKernel{a: make([]float64, n), k: make([]float64, n)}
	for i := range n {
		f.a[i], f.k[i] = float64(i%7)-3-0.01*float64(i), 1+0.5*float64(i%5)
	}
	f.a[0] = -1e6 // belongs to the fixed DOF and must not appear in the result
	return f
}

func TestLOBPCGFindsSmallestEigenvaluesOfIndefinitePencil(t *testing.T) {
	f := newFakeDiagonalKernel(200)
	cfg := DefaultLOBPCGConfig()
	cfg.Tol = 1e-8
	res, err := SolveLOBPCG(f, cfg)
	if err != nil {
		t.Fatalf("SolveLOBPCG: %v", err)
	}
	want := make([]float64, 0, 200)
	for i := 1; i < 200; i++ {
		want = append(want, f.a[i]/f.k[i])
	}
	m := newSymmetricMatrix(len(want))
	for i, v := range want {
		m.set(i, i, v)
	}
	sorted, _ := jacobiEigen(m)
	for i, got := range res.Values {
		if math.Abs(got-sorted[i]) > 1e-8 {
			t.Fatalf("theta[%d] = %v (expected %v)", i, got, sorted[i])
		}
	}
	cfg.WarmStart = res.Block
	again, err := SolveLOBPCG(f, cfg)
	if err != nil || again.Iterations > 2 {
		t.Fatalf("warm start took %d iterations, err=%v (expected <= 2)", again.Iterations, err)
	}
}

func TestLOBPCGReportsKernelAndConfigurationErrors(t *testing.T) {
	for _, name := range []string{"K", "A", "P"} {
		f := newFakeDiagonalKernel(40)
		f.failOn = name
		if _, err := SolveLOBPCG(f, DefaultLOBPCGConfig()); !errors.Is(err, errFakeKernel) {
			t.Fatalf("operator %s: err = %v (expected the kernel error)", name, err)
		}
	}
	cfg := DefaultLOBPCGConfig()
	cfg.Modes = 0
	if _, err := SolveLOBPCG(newFakeDiagonalKernel(8), cfg); err == nil {
		t.Fatal("modes=0 must be refused")
	}
	cfg = DefaultLOBPCGConfig()
	cfg.MaxIters, cfg.AcceptTol = 1, 1e-14
	if _, err := SolveLOBPCG(newFakeDiagonalKernel(200), cfg); err == nil || !strings.Contains(err.Error(), "residual") {
		t.Fatalf("err = %v (expected a residual error for an unconverged block)", err)
	}
}

func TestSolveRitzDropsDependentDirections(t *testing.T) {
	gram := symmetricMatrix{n: 3, a: []float64{1, 0, 1, 0, 1, 0, 1, 0, 1}} // rank 2
	ga := symmetricMatrix{n: 3, a: []float64{2, 0, 2, 0, -1, 0, 2, 0, 2}}
	vals, coef := solveRitz(ga, gram, 3, 1e-10)
	if len(vals) != 2 || len(coef) != 2 || math.Abs(vals[0]+1) > 1e-12 || math.Abs(vals[1]-2) > 1e-12 {
		t.Fatalf("Ritz values = %v (expected [-1 2])", vals)
	}
}

func TestKreisselmeierSteinhauserBoundsTheWorstMode(t *testing.T) {
	value, weights := kreisselmeierSteinhauser([]float64{0.5, 0.5, -1}, 2, 50)
	if value < 1 || value > 1+math.Log(3)/50 {
		t.Fatalf("KS = %v (expected within [1, 1 + ln3/50])", value)
	}
	if math.Abs(weights[0]-0.5) > 1e-9 || math.Abs(weights[1]-0.5) > 1e-9 {
		t.Fatalf("weights = %v (expected equal weights for a repeated mode)", weights)
	}
}

func TestMassInterpolationIsC1AtTheVoidThreshold(t *testing.T) {
	const h = 1e-7
	lo, dLo := massInterpolation(artificialModeDensity - h)
	hi, dHi := massInterpolation(artificialModeDensity)
	if math.Abs(hi-lo) > 2*h || math.Abs(dHi-dLo) > 1e-3 {
		t.Fatalf("mass %v -> %v, slope %v -> %v (expected continuity)", lo, hi, dLo, dHi)
	}
	// m/rho^3 relative to its value at the threshold is r^3 (6 - 5r) with r = rho/t. Its
	// maximum is 1.0935 at r = 0.9 (the price of C1 continuity) and it vanishes in void.
	atThreshold := math.Pow(artificialModeDensity, -2)
	for rho, bound := range map[float64]float64{0.045: 1.0936, 0.025: 0.5, 0.01: 0.05, 0.001: 1e-4} {
		m, _ := massInterpolation(rho)
		if ratio := m / (rho * rho * rho) / atThreshold; ratio > bound {
			t.Fatalf("relative mass/stiffness ratio %v at rho=%v (expected <= %v)", ratio, rho, bound)
		}
	}
}

func TestStabilityConstraintsRejectInvalidConfiguration(t *testing.T) {
	cfg := DefaultStabilityConfig(2700, 100, 2)
	limits, err := NewStabilityConstraints(cfg, 2)
	if err != nil || limits.Count(3) != 6 {
		t.Fatalf("err=%v count=%d (expected two limits for each of 3 cases)", err, limits.Count(3))
	}
	if _, err := NewStabilityConstraints(cfg, 0); err == nil {
		t.Fatal("pitch 0 must be refused")
	}
	cfg.Kernel = nil
	if _, err := NewStabilityConstraints(cfg, 2); err == nil {
		t.Fatal("a missing kernel must be refused")
	}
	if _, err := cpu.NewEigenKernel(nil, nil, cpu.NodalField{}, cpu.SolveConfig{}); err == nil {
		t.Fatal("an empty hierarchy must be refused")
	}
	var _ opt.ConstraintSource = limits
}
