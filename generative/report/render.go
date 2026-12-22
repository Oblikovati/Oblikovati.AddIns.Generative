// SPDX-License-Identifier: Apache-2.0

package report

import (
	"bytes"
	_ "embed" // the templates are part of the add-in library
	"encoding/base64"
	"fmt"
	"html/template"
	"strings"
)

//go:embed report.html.tmpl
var pageText string

//go:embed scatter.svg.tmpl
var scatterText string

var page = template.Must(template.Must(template.New("page").Parse(scatterText)).New("report").Parse(pageText))

// HTML writes the report as one file without external references.
//
//	file, err := report.HTML(report.Input{Study: study, Outcomes: outcomes, Pictures: pictures, GeneratedAt: time.Now()})
func HTML(in Input) ([]byte, error) {
	if err := in.Validate(); err != nil {
		return nil, err
	}
	doc := newDocument(in)
	var out bytes.Buffer
	if err := page.ExecuteTemplate(&out, "report", htmlDocument{document: doc, Cards: trustedCards(doc.Cards)}); err != nil {
		return nil, fmt.Errorf("report: write HTML for study %q: %w", in.Study.Name, err)
	}
	return out.Bytes(), nil
}

// htmlDocument replaces the pictures by a type that the template accepts as an address. The
// package itself makes the data URIs from PNG bytes, so they contain no foreign text.
type htmlDocument struct {
	document
	Cards []htmlCard
}

type htmlCard struct {
	card
	Picture template.URL
}

func trustedCards(cards []card) []htmlCard {
	out := make([]htmlCard, len(cards))
	for i, c := range cards {
		out[i] = htmlCard{card: c, Picture: template.URL(c.Picture)}
	}
	return out
}

func dataURI(mediaType string, content []byte) string {
	if len(content) == 0 {
		return ""
	}
	return "data:" + mediaType + ";base64," + base64.StdEncoding.EncodeToString(content)
}

// Markdown writes the same report as one Markdown file with embedded pictures.
//
//	file, err := report.Markdown(input)
func Markdown(in Input) ([]byte, error) {
	if err := in.Validate(); err != nil {
		return nil, err
	}
	doc := newDocument(in)
	var plot bytes.Buffer
	if err := page.ExecuteTemplate(&plot, "scatter", doc.Scatter); err != nil {
		return nil, fmt.Errorf("report: draw plot for study %q: %w", in.Study.Name, err)
	}
	var b strings.Builder
	fmt.Fprintf(&b, "# %s\n\n%s\n\n%s\n\n## Trade-off\n\n![%s](%s)\n\n", plain(doc.Title), doc.Created, plain(doc.Summary), doc.Scatter.Title, dataURI("image/svg+xml", plot.Bytes()))
	writeTable(&b, doc.Results)
	b.WriteString("## Outcomes\n\n")
	for _, c := range doc.Cards {
		writeCard(&b, c)
	}
	for _, t := range doc.Inputs {
		writeTable(&b, t)
	}
	fmt.Fprintf(&b, "_%s_\n", doc.Footnote)
	return []byte(b.String()), nil
}

func writeCard(b *strings.Builder, c card) {
	fmt.Fprintf(b, "### %s\n\n%s\n\n", plain(c.Title), c.Status)
	if c.Picture != "" {
		fmt.Fprintf(b, "![%s](%s)\n\n", plain(c.Title), c.Picture)
	}
	if len(c.Drivers) > 0 {
		fmt.Fprintf(b, "Cost: %s\n\n", plain(joined(c.Drivers)))
	}
	if c.Remark != "" {
		fmt.Fprintf(b, "%s\n\n", plain(c.Remark))
	}
}

func writeTable(b *strings.Builder, t table) {
	fmt.Fprintf(b, "## %s\n\n", t.Title)
	writeRow(b, t.Header)
	writeRow(b, strings.Split(strings.Repeat("---,", len(t.Header)-1)+"---", ","))
	for _, row := range t.Rows {
		writeRow(b, row)
	}
	b.WriteString("\n")
}

func writeRow(b *strings.Builder, cells []string) {
	for _, c := range cells {
		fmt.Fprintf(b, "| %s ", plain(c))
	}
	b.WriteString("|\n")
}

// plain protects the document from names that contain Markdown or HTML syntax.
func plain(text string) string {
	return markdownEscapes.Replace(text)
}

var markdownEscapes = strings.NewReplacer("\\", "\\\\", "|", "\\|", "<", "&lt;", "\n", " ", "*", "\\*", "_", "\\_", "[", "\\[", "`", "\\`")
