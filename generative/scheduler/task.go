// SPDX-License-Identifier: Apache-2.0

package scheduler

import "fmt"

// phase is one part of a task. run does one short unit of work, so that the queue can stop
// the task between two calls; fraction is the completed share of the phase.
type phase struct {
	name   string
	weight float64
	run    func() (fraction float64, done bool, err error)
}

// once adapts work without intermediate steps.
func once(name string, weight float64, work func() error) phase {
	return phase{name: name, weight: weight, run: func() (float64, bool, error) { return 1, true, work() }}
}

// task is a resumable sequence of phases.
type task struct {
	phases []phase
	at     int
	res    *resources
}

// step advances the task once and returns the total progress.
func (t *task) step() (progress float64, done bool, err error) {
	p := t.phases[t.at]
	fraction, finished, err := p.run()
	if err != nil {
		return 0, false, fmt.Errorf("%s: %w", p.name, err)
	}
	total, complete := 0.0, 0.0
	for i, q := range t.phases {
		total += q.weight
		if i < t.at {
			complete += q.weight
		}
	}
	if finished {
		fraction = 1
		t.at++
	}
	return (complete + fraction*p.weight) / total, t.at == len(t.phases), nil
}

func (t *task) phaseName() string { return t.phases[min(t.at, len(t.phases)-1)].name }

func (t *task) close() {
	if t != nil {
		t.res.close()
	}
}
