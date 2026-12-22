// SPDX-License-Identifier: Apache-2.0

package model

// Snapshot returns a deep copy with the same identity. A running job keeps its snapshot, so
// later edits in the workbench do not change a study that is being solved (#16).
//
//	job.Study = study.Snapshot()
func (st *Study) Snapshot() *Study { return cloneStudy(st, st.ID, st.Name) }

// HasGravity reports whether any load case has a gravity load.
//
//	if study.HasGravity() { ... }
func (st *Study) HasGravity() bool {
	for _, lc := range st.LoadCases {
		for _, l := range lc.Loads {
			if l.Kind == LoadGravity {
				return true
			}
		}
	}
	return false
}
