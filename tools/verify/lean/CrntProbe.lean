import CRNT.Interop.NetworkData
import CRNT.Decision.DirectedReachability

open CRNT

namespace CytoweaveProbe

set_option maxHeartbeats 2000000

def oneWay : NetworkData :=
  { numSpecies := 2
    reactions := #[{ source := #[1, 0], target := #[0, 1] }] }

def twoWay : NetworkData :=
  { numSpecies := 2
    reactions :=
      #[{ source := #[1, 0], target := #[0, 1] },
        { source := #[0, 1], target := #[1, 0] }] }

theorem oneWay_numReactions :
    oneWay.toNetwork.numReactions = 1 := by
  rw [NetworkData.toNetwork_numReactions]
  rfl

theorem twoWay_numReactions :
    twoWay.toNetwork.numReactions = 2 := by
  rw [NetworkData.toNetwork_numReactions]
  rfl

theorem twoWay_weaklyReversible :
    twoWay.toNetwork.WeaklyReversible := by
  decide +kernel

theorem oneWay_not_weaklyReversible :
    ¬ oneWay.toNetwork.WeaklyReversible := by
  decide +kernel

/-- info: 'CytoweaveProbe.oneWay_numReactions' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms oneWay_numReactions

/-- info: 'CytoweaveProbe.twoWay_numReactions' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms twoWay_numReactions

/-- info: 'CytoweaveProbe.twoWay_weaklyReversible' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms twoWay_weaklyReversible

/-- info: 'CytoweaveProbe.oneWay_not_weaklyReversible' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms oneWay_not_weaklyReversible


end CytoweaveProbe
