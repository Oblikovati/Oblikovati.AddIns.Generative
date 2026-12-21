// SPDX-License-Identifier: Apache-2.0

package ui

// themeGlyphSVG returns a compact 24x24 dual-theme inline SVG glyph using
// Oblikovati's sentinel CSS classes (.f-icon-body-top, .s-icon-body-stroke,
// .s-accent-selection-bright) so icons retheme across Dark, Light, and High-Contrast.
const (
	glyphWorkbench = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><g id="layer-body"><path d="M4,6 L12,12 L20,6 L20,18 L12,12 L4,18 Z" class="f-icon-body-top s-icon-body-stroke" fill="#D2D7E2" stroke="#181B22" stroke-width="1.5"/></g><g id="layer-accent"><circle cx="12" cy="12" r="2.5" class="f-accent-selection-bright" fill="#2DD4BF"/></g></svg>`
	glyphSmall     = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><g id="layer-body"><rect x="2" y="2" width="12" height="12" rx="2" class="f-icon-body-top s-icon-body-stroke" fill="#D2D7E2" stroke="#181B22" stroke-width="1.2"/></g><g id="layer-accent"><circle cx="8" cy="8" r="2.5" class="f-accent-selection-bright" fill="#2DD4BF"/></g></svg>`
)
