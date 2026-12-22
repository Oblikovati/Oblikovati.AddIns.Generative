// SPDX-License-Identifier: Apache-2.0

// Package report writes the comparison of the outcomes of a study as self-contained HTML and
// Markdown documents (#18).
package report

import (
	"fmt"
	"slices"
	"strings"
	"time"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
)

// Input is the content of a report. Pictures holds one PNG file per outcome ID.
type Input struct {
	Study       *model.Study
	Outcomes    []outcome.Outcome
	Pictures    map[string][]byte
	GeneratedAt time.Time
}

// Validate reports an input without results.
//
//	err := input.Validate()
func (in Input) Validate() error {
	if in.Study == nil || !slices.ContainsFunc(in.Outcomes, func(o outcome.Outcome) bool { return o.Final() != nil }) {
		return fmt.Errorf("report: study=%v outcomes=%d (expected a study and >= 1 outcome with a result)", in.Study != nil, len(in.Outcomes))
	}
	return nil
}

// table is one section with a header row.
type table struct {
	Title  string
	Header []string
	Rows   [][]string
}

// card is one outcome with its picture and the cost drivers.
type card struct {
	Title   string
	Status  string
	Picture string // data URI
	Remark  string
	Drivers []string
}

// document is the content that both formats share.
type document struct {
	Title    string
	Created  string
	Summary  string
	Inputs   []table
	Results  table
	Cards    []card
	Scatter  scatter
	Footnote string
}

const footnote = "The computation uses linear static analysis with voxel elements. The cost index compares the outcomes of this study: 100 is the lowest cost. It is not a quotation. Make a verification analysis before you manufacture a part."

func newDocument(in Input) document {
	front := outcome.ParetoFront(in.Outcomes)
	doc := document{
		Title: "Generative Design Report: " + in.Study.Name, Created: in.GeneratedAt.Format("2006-01-02 15:04"),
		Summary: summary(in, front), Results: resultTable(in.Outcomes, front),
		Inputs:   []table{objectiveTable(in.Study), geometryTable(in.Study), loadTable(in.Study), materialTable(in.Study), methodTable(in.Study)},
		Scatter:  newScatter(in.Outcomes, outcome.AxisMass, outcome.AxisCost),
		Footnote: footnote,
	}
	for _, o := range in.Outcomes {
		if o.Final() != nil {
			doc.Cards = append(doc.Cards, newCard(o, in.Pictures[o.ID]))
		}
	}
	return doc
}

// summary names the best compromise, or says that no design is acceptable.
func summary(in Input, front []string) string {
	complete := 0
	for _, o := range in.Outcomes {
		if o.Final() != nil {
			complete++
		}
	}
	text := fmt.Sprintf("%d of %d outcomes have a result.", complete, len(in.Outcomes))
	if len(front) == 0 {
		return text + " No outcome meets all limits of the study."
	}
	best := in.Outcomes[slices.IndexFunc(in.Outcomes, func(o outcome.Outcome) bool { return o.ID == front[0] })]
	return fmt.Sprintf("%s The best compromise is %s with %s kg.", text, best.Name(), number(best.Final().Metrics.MassKg))
}

func resultTable(all []outcome.Outcome, front []string) table {
	t := table{Title: "Comparison", Header: []string{"No.", "Material", "Method", "Status", "Limits", "Pareto"}}
	for _, a := range outcome.Axes() {
		t.Header = append(t.Header, a.Title())
	}
	for _, o := range all {
		row := []string{fmt.Sprint(o.Number), o.Material.Name, o.Spec.Method.Label(), string(o.Status), "–", ""}
		if cp := o.Final(); cp != nil {
			row[3], row[4] = o.Tier.Label(), yesNo(cp.LimitsMet, "met", "not met")
		}
		row[5] = yesNo(slices.Contains(front, o.ID), "yes", "")
		for _, a := range outcome.Axes() {
			row = append(row, metric(o.Final(), a))
		}
		t.Rows = append(t.Rows, row)
	}
	return t
}

func newCard(o outcome.Outcome, picture []byte) card {
	c := card{Title: o.Name(), Status: o.Tier.Label(), Remark: o.Message, Picture: dataURI("image/png", picture)}
	estimate := o.Final().Metrics.Cost
	for _, item := range estimate.Items {
		if estimate.TotalUSD > 0 {
			c.Drivers = append(c.Drivers, fmt.Sprintf("%s %.0f %%", item.Label, 100*item.USD/estimate.TotalUSD))
		}
	}
	return c
}

func metric(cp *outcome.Checkpoint, axis outcome.Axis) string {
	if cp == nil {
		return "–"
	}
	if v, ok := axis.Value(cp.Metrics); ok {
		return number(v)
	}
	return "–"
}

func number(v float64) string {
	if v >= 1000 && v < 1e9 {
		return fmt.Sprintf("%.0f", v)
	}
	return fmt.Sprintf("%.4g", v)
}

func yesNo(condition bool, yes, no string) string {
	if condition {
		return yes
	}
	return no
}

func joined(parts []string) string { return strings.Join(parts, ", ") }
