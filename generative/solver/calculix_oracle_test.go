// SPDX-License-Identifier: Apache-2.0

package solver_test

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/opt"
)

// ccxOracle runs the CalculiX solver named by OBK_CCX_BIN on decks that reuse the H8
// mesh of a ConstraintState with C3D8I elements.
type ccxOracle struct{ bin, dir string }

func newCCXOracle(t *testing.T) ccxOracle {
	t.Helper()
	bin := os.Getenv("OBK_CCX_BIN")
	if bin == "" {
		t.Skip("OBK_CCX_BIN is not set; the closed-form tests still run")
	}
	return ccxOracle{bin: bin, dir: t.TempDir()}
}

func (o ccxOracle) firstEigenvalue(t *testing.T, st opt.ConstraintState, step string, column int) float64 {
	t.Helper()
	if err := os.WriteFile(filepath.Join(o.dir, "job.inp"), []byte(ccxDeck(st)+step), 0o600); err != nil {
		t.Fatalf("write deck: %v", err)
	}
	cmd := exec.Command(o.bin, "-i", "job")
	cmd.Dir = o.dir
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("ccx: %v\n%s", err, out)
	}
	return parseFirstMode(t, filepath.Join(o.dir, "job.dat"), column)
}

func ccxDeck(st opt.ConstraintState) string {
	var b strings.Builder
	b.WriteString("*NODE,NSET=NALL\n")
	for i, p := range st.Grid.NodeCoords {
		fmt.Fprintf(&b, "%d,%.9g,%.9g,%.9g\n", i+1, p[0], p[1], p[2])
	}
	b.WriteString("*ELEMENT,TYPE=C3D8I,ELSET=EALL\n")
	for e, c := range st.Grid.Levels[0].ElemNodes {
		fmt.Fprintf(&b, "%d", e+1)
		for _, n := range c {
			fmt.Fprintf(&b, ",%d", n+1)
		}
		b.WriteString("\n")
	}
	fmt.Fprintf(&b, "*MATERIAL,NAME=M\n*ELASTIC\n%g,%g\n*DENSITY\n%g\n*SOLID SECTION,ELSET=EALL,MATERIAL=M\n", steelMPa, steelNu, steelDensity*1e-12)
	b.WriteString("*BOUNDARY\n")
	for _, c := range st.Cases[0].Constraints.ConstrainedNodes {
		fmt.Fprintf(&b, "%d,1,3\n", c.NodeID+1)
	}
	return b.String()
}

func ccxLoads(st opt.ConstraintState) string {
	var b strings.Builder
	b.WriteString("*CLOAD\n")
	for i, f := range st.Cases[0].StaticForcesN {
		if f != 0 {
			fmt.Fprintf(&b, "%d,%d,%.12g\n", i/3+1, i%3+1, f)
		}
	}
	return b.String()
}

func parseFirstMode(t *testing.T, path string, column int) float64 {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open ccx result: %v", err)
	}
	defer func() { _ = f.Close() }()
	for sc := bufio.NewScanner(f); sc.Scan(); {
		fields := strings.Fields(sc.Text())
		if len(fields) <= column || fields[0] != "1" {
			continue
		}
		v, err := strconv.ParseFloat(fields[column], 64)
		if err != nil {
			t.Fatalf("parse %q: %v", sc.Text(), err)
		}
		return v
	}
	t.Fatalf("%s has no first mode", path)
	return 0
}

func TestEigenvaluesMatchCalculiX(t *testing.T) {
	oracle := newCCXOracle(t)
	st := strutState(t, 80, 6, 1, types.Vector{X: -1}, 1000, solidDensity)
	hz, err := newLimits(t, st, 1, 0).ModalFrequencies(st, 0)
	if err != nil {
		t.Fatalf("ModalFrequencies: %v", err)
	}
	factors, err := newLimits(t, st, 0, 1).BucklingFactors(st, 0)
	if err != nil {
		t.Fatalf("BucklingFactors: %v", err)
	}
	wantHz := oracle.firstEigenvalue(t, st, "*STEP\n*FREQUENCY\n4\n*END STEP\n", 3)
	wantFactor := oracle.firstEigenvalue(t, st, "*STEP\n*BUCKLE\n2\n"+ccxLoads(st)+"*END STEP\n", 1)
	t.Logf("f1 = %.3f Hz (ccx %.3f), lambda1 = %.4f (ccx %.4f)", hz[0], wantHz, factors[0], wantFactor)
	if math.Abs(hz[0]-wantHz)/wantHz > 0.03 || math.Abs(factors[0]-wantFactor)/wantFactor > 0.03 {
		t.Fatalf("f1 %.3f vs %.3f Hz, lambda1 %.4f vs %.4f (expected < 3%% difference)", hz[0], wantHz, factors[0], wantFactor)
	}
}
