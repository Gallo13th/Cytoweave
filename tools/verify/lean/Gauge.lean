import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

variable {ι K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

theorem gauge_symmetry (g c : K) (x : ι → K) (hc : 0 < c) :
    ∀ i, (g / c) * (c * x i) = g * x i := by
  intro i
  have hc0 : c ≠ 0 := hc.ne'
  field_simp [hc0]

theorem factor_unique (g g' : K) (x x' : ι → K)
    (_hg : g ≠ 0) (hg' : g' ≠ 0)
    (h : ∀ i, g * x i = g' * x' i) :
    ∀ i, x' i = (g / g') * x i := by
  intro i
  calc
    x' i = (g' * x' i) / g' := by
      field_simp [hg']
    _ = (g * x i) / g' := by
      rw [← h i]
    _ = (g / g') * x i := by
      field_simp [hg']

theorem anchor_gains (g g' : K) (x x' : ι → K) (j : ι)
    (h : ∀ i, g * x i = g' * x' i)
    (hj : x j = x' j) (hxj : x j ≠ 0) :
    g = g' := by
  have h0 := h j
  rw [hj] at h0
  have hx' : x' j ≠ 0 := by simpa [hj] using hxj
  exact mul_right_cancel₀ hx' h0

theorem counterexample_gains_2_1 :
    (2 : K) * 1 = 1 * 2 ∧ (2 : K) ≠ 1 ∧ (1 : K) ≠ 2 := by
  have h21 : (2 : K) ≠ 1 := by
    intro h
    have h10 : (1 : K) = 0 := by
      calc
        (1 : K) = 2 - 1 := by ring
        _ = 1 - 1 := by rw [h]
        _ = 0 := by ring
    exact one_ne_zero h10
  refine ⟨by ring, h21, ?_⟩
  intro h
  exact h21 h.symm

#print axioms gauge_symmetry
#print axioms factor_unique
#print axioms anchor_gains
#print axioms counterexample_gains_2_1
