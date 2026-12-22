import Mathlib.Tactic.Linarith
import Mathlib.Analysis.Calculus.Deriv.MeanValue

namespace CytoweaveCases

theorem steady_state_ratio
    (k1 k2 a b : ℝ) (hk1 : 0 < k1)
    (hb : 0 < b)
    (h : k1 * a * b - k2 * b = 0) :
    a = k2 / k1 := by
  have h_eq : k1 * a * b = k2 * b := sub_eq_zero.mp h
  have hb_ne : b ≠ 0 := ne_of_gt hb
  have h_mul : k1 * a = k2 := mul_right_cancel₀ hb_ne h_eq
  have hk1_ne : k1 ≠ 0 := ne_of_gt hk1
  apply (eq_div_iff hk1_ne).mpr
  rw [mul_comm]
  exact h_mul

theorem no_periodic_positive_solution
    (k : ℝ) (hk : 0 < k) (a : ℝ → ℝ)
    (ha : ∀ t, 0 < a t)
    (hderiv : ∀ t, HasDerivAt a (-(k * a t)) t) :
    ∀ t T : ℝ, 0 < T → a (t + T) ≠ a t := by
  have hneg : ∀ x, deriv a x < 0 := by
    intro x
    rw [(hderiv x).deriv]
    have hprod : 0 < k * a x := mul_pos hk (ha x)
    linarith
  have hstrict : StrictAnti a := strictAnti_of_deriv_neg hneg
  intro t T hT
  have ht_lt : t < t + T := by linarith
  have hlt : a (t + T) < a t := hstrict ht_lt
  exact ne_of_lt hlt

end CytoweaveCases

/-- info: 'CytoweaveCases.steady_state_ratio' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CytoweaveCases.steady_state_ratio
/-- info: 'CytoweaveCases.no_periodic_positive_solution' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms CytoweaveCases.no_periodic_positive_solution
