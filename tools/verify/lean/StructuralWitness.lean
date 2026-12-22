import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic.Ring
import Mathlib.Algebra.Ring.Periodic

namespace CytoweaveWitness

theorem no_positive_period
    {m : ℕ} (s : Fin m → ℝ) (v : ℝ → Fin m → ℝ) (a : ℝ → ℝ)
    (hs_nonneg : ∀ i, 0 ≤ s i)
    (hs_ne : s ≠ 0)
    (hv_pos : ∀ t i, 0 < v t i)
    (ha_deriv : ∀ t, HasDerivAt a (∑ i : Fin m, s i * v t i) t) :
    ¬ ∃ T : ℝ, 0 < T ∧ Function.Periodic a T := by
  have hpos_exists : ∃ i : Fin m, 0 < s i := by
    by_contra h
    apply hs_ne
    funext i
    exact le_antisymm
      (le_of_not_gt (by intro hi; exact h ⟨i, hi⟩))
      (hs_nonneg i)
  have hderiv_pos : ∀ t : ℝ, 0 < deriv a t := by
    intro t
    rw [(ha_deriv t).deriv]
    refine Finset.sum_pos' (s := Finset.univ) ?_ ?_
    · intro i _
      exact mul_nonneg (hs_nonneg i) (le_of_lt (hv_pos t i))
    · rcases hpos_exists with ⟨i, hi⟩
      exact ⟨i, Finset.mem_univ i, mul_pos hi (hv_pos t i)⟩
  have hmono : StrictMono a := strictMono_of_deriv_pos hderiv_pos
  rintro ⟨T, hT, hper⟩
  have hlt : a 0 < a (0 + T) := hmono (by simpa using hT)
  have heq : a (0 + T) = a 0 := hper 0
  exact (ne_of_lt hlt) heq.symm

theorem positive_steady_state
    {u w k₁ k₂ q x : ℝ}
    (_hu : 0 < u) (hw : 0 < w)
    (_hk₁ : 0 < k₁) (hk₂ : 0 < k₂)
    (hq : 0 < q)
    (heq : u * k₁ * q - w * k₂ * (q * x) = 0) :
    x = (u * k₁) / (w * k₂) := by
  have hq_ne : q ≠ 0 := ne_of_gt hq
  have hwk_ne : w * k₂ ≠ 0 :=
    mul_ne_zero (ne_of_gt hw) (ne_of_gt hk₂)
  have hEq : u * k₁ * q = w * k₂ * (q * x) := sub_eq_zero.mp heq
  have hCancel : u * k₁ = w * k₂ * x := by
    apply mul_right_cancel₀ hq_ne
    calc
      (u * k₁) * q = u * k₁ * q := rfl
      _ = w * k₂ * (q * x) := hEq
      _ = (w * k₂ * x) * q := by ring
  apply (eq_div_iff hwk_ne).mpr
  calc
    x * (w * k₂) = w * k₂ * x := by ring
    _ = u * k₁ := hCancel.symm

end CytoweaveWitness

/-- info: 'CytoweaveWitness.no_positive_period' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CytoweaveWitness.no_positive_period
/-- info: 'CytoweaveWitness.positive_steady_state' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CytoweaveWitness.positive_steady_state
