import CRNT.Interop.Analysis

open CRNT

namespace CytoweaveProbe

theorem structuralFields (d : NetworkData) :
    d.analyze.numSpecies = d.numSpecies ∧
    d.analyze.numReactions = d.reactions.size ∧
    d.analyze.numComplexes = d.toNetwork.numComplexes ∧
    d.analyze.numLinkageClasses = d.toNetwork.numLinkageClasses ∧
    d.analyze.numStrongLinkageClasses = d.toNetwork.numStrongLinkageClasses ∧
    d.analyze.stoichRank = d.toNetwork.stoichRank ∧
    d.analyze.deficiency = d.toNetwork.deficiency ∧
    d.analyze.conservationLawDim =
      Module.finrank ℝ (orthSum d.toNetwork.stoichSubspace) ∧
    (d.analyze.weaklyReversible = true ↔ d.toNetwork.WeaklyReversible) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rfl
  · exact d.toNetwork_numReactions
  · rfl
  · exact d.analyze_numLinkageClasses_eq
  · exact d.analyze_numStrongLinkageClasses_eq
  · exact d.analyze_stoichRank_eq
  · exact d.analyze_deficiency_eq
  · exact d.analyze_conservationLawDim_eq
  · exact decide_eq_true_iff

end CytoweaveProbe

/-- info: 'CytoweaveProbe.structuralFields' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CytoweaveProbe.structuralFields
