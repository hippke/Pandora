import Pandora.Defs
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic

/-!
# Vernier Reparametrisation Jacobian, Conditional Prior, and Weights

Formalisation of Paper Appendix A.1–A.2 and Section 3:
- Derivative of `r ↦ nativePeriod PB n r` and determinant of the triangular 2×2 Jacobian
- Bounds, flatness (`n ≥ 7`, `n ≥ 50`), and normalisation of `vernierCondPriorR`
- Direct conditional inverse CDF `condInvR` and its drift `condInvR n u - u`
- Exact cancellation between `orbitProposal` and `vernierWeight`
-/

namespace Pandora.Vernier

/-- Derivative of the inverse vernier period map `r ↦ P_B / (n + r)`. -/
theorem hasDerivAt_nativePeriod (PB : ℝ) (n : ℕ) {r : ℝ} (hr : (n : ℝ) + r ≠ 0) :
    HasDerivAt (fun r => nativePeriod PB n r) (-PB / ((n : ℝ) + r) ^ 2) r := by
  have h1 : HasDerivAt (fun r : ℝ => (n : ℝ) + r) 1 r := (hasDerivAt_id r).const_add (n : ℝ)
  have h2 : HasDerivAt (fun r : ℝ => PB / ((n : ℝ) + r))
      ((0 * ((n : ℝ) + r) - PB * 1) / ((n : ℝ) + r) ^ 2) r :=
    (hasDerivAt_const r PB).div h1 hr
  have hEq : (0 * ((n : ℝ) + r) - PB * 1) / ((n : ℝ) + r) ^ 2 = -PB / ((n : ℝ) + r) ^ 2 := by
    ring
  rw [hEq] at h2
  exact h2

/-- Determinant of the triangular 2×2 Jacobian of `(r, φ_c) ↦ (P_s, τ)` (Paper App. A.1 Eq. (A.1)):
the off-diagonal shear `t_ref / P_B` drops out, leaving `P_B / (n + r)^2 = P_s^2 / P_B`. -/
theorem jacobian_det_vernier (tRef : ℝ) {PB : ℝ} (hPB : PB ≠ 0) (n : ℕ) {r : ℝ}
    (hr : (n : ℝ) + r ≠ 0) :
    Matrix.det ![![-PB / ((n : ℝ) + r) ^ 2, 0], ![tRef / PB, -1]] =
        PB / ((n : ℝ) + r) ^ 2 ∧
      Matrix.det ![![-PB / ((n : ℝ) + r) ^ 2, 0], ![tRef / PB, -1]] =
        (nativePeriod PB n r) ^ 2 / PB := by
  have hdet :
      Matrix.det ![![-PB / ((n : ℝ) + r) ^ 2, 0], ![tRef / PB, -1]] =
        PB / ((n : ℝ) + r) ^ 2 := by
    change Matrix.det (Matrix.of ![![-PB / ((n : ℝ) + r) ^ 2, 0], ![tRef / PB, -1]]) = _
    rw [Matrix.det_fin_two_of]
    ring
  refine ⟨hdet, ?_⟩
  rw [hdet, nativePeriod]
  field_simp [hPB, hr]

/-- Bounds on the conditional prior density `π(r | n) = n(n + 1) / (n + r)^2` for `r ∈ [0, 1)`. -/
theorem vernierCondPriorR_bounds {n : ℕ} (hn : 1 ≤ n) {r : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1) :
    (n : ℝ) / ((n : ℝ) + 1) ≤ vernierCondPriorR n r ∧
      vernierCondPriorR n r ≤ ((n : ℝ) + 1) / (n : ℝ) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hn1_pos : (0 : ℝ) < (n : ℝ) + 1 := by linarith
  have hnr_pos : (0 : ℝ) < (n : ℝ) + r := by linarith
  have hsq_lo : (n : ℝ) ^ 2 ≤ ((n : ℝ) + r) ^ 2 := by nlinarith
  have hsq_hi : ((n : ℝ) + r) ^ 2 ≤ ((n : ℝ) + 1) ^ 2 := by nlinarith
  unfold vernierCondPriorR
  constructor
  · rw [div_le_div_iff₀ hn1_pos (sq_pos_of_pos hnr_pos)]
    nlinarith
  · rw [div_le_div_iff₀ (sq_pos_of_pos hnr_pos) hn_pos]
    nlinarith

/-- Uniform flatness bound `|π(r | n) - 1| ≤ 1 / n` for all `n ≥ 1` and `r ∈ [0, 1)`. -/
theorem abs_vernierCondPriorR_sub_one_le {n : ℕ} (hn : 1 ≤ n) {r : ℝ}
    (hr0 : 0 ≤ r) (hr1 : r < 1) :
    |vernierCondPriorR n r - 1| ≤ 1 / (n : ℝ) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hn1_pos : (0 : ℝ) < (n : ℝ) + 1 := by linarith
  obtain ⟨hlo, hhi⟩ := vernierCondPriorR_bounds hn hr0 hr1
  rw [abs_sub_le_iff]
  constructor
  · have : ((n : ℝ) + 1) / (n : ℝ) - 1 = 1 / (n : ℝ) := by field_simp [hn_pos.ne']; ring
    linarith
  · have h1 : 1 - (n : ℝ) / ((n : ℝ) + 1) = 1 / ((n : ℝ) + 1) := by field_simp [hn1_pos.ne']; ring
    have h2 : 1 / ((n : ℝ) + 1) ≤ 1 / (n : ℝ) :=
      one_div_le_one_div_of_le hn_pos (by linarith)
    linarith

/-- For `n ≥ 7`, the conditional prior density deviates from uniform by at most `1 / 7`. -/
theorem vernierCondPriorR_flat_n7 {n : ℕ} (hn : 7 ≤ n) {r : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1) :
    |vernierCondPriorR n r - 1| ≤ 1 / 7 := by
  have h1 := abs_vernierCondPriorR_sub_one_le (by omega : 1 ≤ n) hr0 hr1
  have h2 : (1 : ℝ) / (n : ℝ) ≤ 1 / 7 :=
    one_div_le_one_div_of_le (by norm_num) (by exact_mod_cast hn)
  exact h1.trans h2

/-- For `n ≥ 50`, the conditional prior density deviates from uniform by at most `1 / 50`. -/
theorem vernierCondPriorR_flat_n50 {n : ℕ} (hn : 50 ≤ n) {r : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1) :
    |vernierCondPriorR n r - 1| ≤ 1 / 50 := by
  have h1 := abs_vernierCondPriorR_sub_one_le (by omega : 1 ≤ n) hr0 hr1
  have h2 : (1 : ℝ) / (n : ℝ) ≤ 1 / 50 :=
    one_div_le_one_div_of_le (by norm_num) (by exact_mod_cast hn)
  exact h1.trans h2

/-- Integral of `1 / (n + r)^2` from `0` to any `b ≥ 0` for `n ≥ 1`. -/
theorem integral_inv_sq_zero_to {n : ℕ} (hn : 1 ≤ n) {b : ℝ} (hb : 0 ≤ b) :
    ∫ r in (0 : ℝ)..b, (1 : ℝ) / ((n : ℝ) + r) ^ 2 = 1 / (n : ℝ) - 1 / ((n : ℝ) + b) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hderiv : ∀ x ∈ Set.uIcc (0 : ℝ) b,
      HasDerivAt (fun r : ℝ => -((n : ℝ) + r)⁻¹) ((1 : ℝ) / ((n : ℝ) + x) ^ 2) x := by
    intro x hx
    rw [Set.uIcc_of_le hb] at hx
    have hx_ne : (n : ℝ) + x ≠ 0 := by linarith [hx.1]
    have h1 : HasDerivAt (fun r : ℝ => (n : ℝ) + r) 1 x := (hasDerivAt_id x).const_add (n : ℝ)
    have h2 : HasDerivAt (fun r : ℝ => -((n : ℝ) + r)⁻¹) (-(-1 / ((n : ℝ) + x) ^ 2)) x :=
      (h1.inv hx_ne).neg
    have hEq : -(-1 / ((n : ℝ) + x) ^ 2) = 1 / ((n : ℝ) + x) ^ 2 := by ring
    rw [hEq] at h2
    exact h2
  have hcont : ContinuousOn (fun r : ℝ => (1 : ℝ) / ((n : ℝ) + r) ^ 2) (Set.uIcc (0 : ℝ) b) := by
    rw [Set.uIcc_of_le hb]
    refine continuousOn_const.div ?_ ?_
    · exact (continuousOn_const.add continuousOn_id).pow 2
    · intro x hx
      have hx_ne : (n : ℝ) + x ≠ 0 := by linarith [hx.1]
      exact pow_ne_zero 2 hx_ne
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hcont.intervalIntegrable]
  simp only [add_zero, one_div]
  ring

/-- Integral of `1 / (n + r)^2` over the unit interval `[0, 1]` equals `1/n - 1/(n + 1)`. -/
theorem integral_inv_sq_unit {n : ℕ} (hn : 1 ≤ n) :
    ∫ r in (0 : ℝ)..1, (1 : ℝ) / ((n : ℝ) + r) ^ 2 = 1 / (n : ℝ) - 1 / ((n : ℝ) + 1) :=
  integral_inv_sq_zero_to hn zero_le_one

/-- The conditional prior density `π(r | n)` integrates to `1` on `[0, 1]` (Paper Eq. (A.4)). -/
theorem integral_vernierCondPriorR {n : ℕ} (hn : 1 ≤ n) :
    ∫ r in (0 : ℝ)..1, vernierCondPriorR n r = 1 := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hn1_pos : (0 : ℝ) < (n : ℝ) + 1 := by linarith
  have hfun : (fun r => vernierCondPriorR n r) =
      fun r => ((n : ℝ) * ((n : ℝ) + 1)) * ((1 : ℝ) / ((n : ℝ) + r) ^ 2) := by
    ext r
    unfold vernierCondPriorR
    ring
  rw [hfun, intervalIntegral.integral_const_mul, integral_inv_sq_unit hn]
  field_simp [hn_pos.ne', hn1_pos.ne']
  ring

/-- Direct conditional inverse CDF `u ↦ u n / (n + 1 - u)` (Paper App. A.2). -/
noncomputable def condInvR (n : ℕ) (u : ℝ) : ℝ :=
  u * (n : ℝ) / ((n : ℝ) + 1 - u)

/-- The conditional CDF evaluated at `condInvR n u` equals `u` for `u ∈ [0, 1]`. -/
theorem integral_vernierCondPriorR_condInvR {n : ℕ} (hn : 1 ≤ n) {u : ℝ} (hu0 : 0 ≤ u)
    (hu1 : u ≤ 1) :
    ∫ r in (0 : ℝ)..condInvR n u, vernierCondPriorR n r = u := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hden_pos : (0 : ℝ) < (n : ℝ) + 1 - u := by linarith
  have hinv_nn : 0 ≤ condInvR n u := div_nonneg (mul_nonneg hu0 hn_pos.le) hden_pos.le
  have hfun : (fun r => vernierCondPriorR n r) =
      fun r => ((n : ℝ) * ((n : ℝ) + 1)) * ((1 : ℝ) / ((n : ℝ) + r) ^ 2) := by
    ext r
    unfold vernierCondPriorR
    ring
  rw [hfun, intervalIntegral.integral_const_mul, integral_inv_sq_zero_to hn hinv_nn]
  unfold condInvR
  have hsum_pos : (0 : ℝ) < (n : ℝ) + u * (n : ℝ) / ((n : ℝ) + 1 - u) := by
    have : 0 ≤ u * (n : ℝ) / ((n : ℝ) + 1 - u) := hinv_nn
    linarith
  field_simp [hn_pos.ne', hden_pos.ne', hsum_pos.ne']
  ring

/-- Exact drift of the conditional inverse CDF relative to the identity (Paper App. A.2). -/
theorem condInvR_sub_self {n : ℕ} (hn : 1 ≤ n) {u : ℝ} (_hu0 : 0 ≤ u) (hu1 : u ≤ 1) :
    condInvR n u - u = -(u * (1 - u)) / ((n : ℝ) + 1 - u) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hden_ne : (n : ℝ) + 1 - u ≠ 0 := by linarith
  unfold condInvR
  field_simp [hden_ne]
  ring

/-- Exact cancellation between `orbitProposal` and `vernierWeight`:
`q(n) * w(r, n | P_B) = π_P(P_s) * P_B / (n + r)^2` on `[P_lo, P_max]`, and `0` outside. -/
theorem orbitProposal_mul_vernierWeight (πP : ℝ → ℝ) {PB : ℝ} (_hPB : 0 < PB)
    (P_lo P_max : ℝ) {nMin nMax n : ℕ} (hnMin : 1 ≤ nMin) (hlo : nMin ≤ n) (hhi : n ≤ nMax)
    {r : ℝ} (hr0 : 0 ≤ r) (_hr1 : r < 1) :
    orbitProposal nMin nMax n * vernierWeight πP PB P_lo P_max nMin nMax n r =
      if P_lo ≤ nativePeriod PB n r ∧ nativePeriod PB n r ≤ P_max then
        πP (nativePeriod PB n r) * (PB / ((n : ℝ) + r) ^ 2)
      else 0 := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr (hnMin.trans hlo)
  have hn1_pos : (0 : ℝ) < (n : ℝ) + 1 := by linarith
  have hnMin_pos : (0 : ℝ) < (nMin : ℝ) := Nat.cast_pos.mpr hnMin
  have hnMax1_pos : (0 : ℝ) < (nMax : ℝ) + 1 := by
    have : (nMin : ℝ) ≤ (nMax : ℝ) := by exact_mod_cast (hlo.trans hhi)
    linarith
  have hQ_ne : orbitProposalNorm nMin nMax ≠ 0 := by
    unfold orbitProposalNorm
    have hlt : (nMin : ℝ) < (nMax : ℝ) + 1 := by
      have : (nMin : ℝ) ≤ (nMax : ℝ) := by exact_mod_cast (hlo.trans hhi)
      linarith
    have hlt' : (1 : ℝ) / ((nMax : ℝ) + 1) < 1 / (nMin : ℝ) :=
      one_div_lt_one_div_of_lt hnMin_pos hlt
    linarith
  have hnr_ne : (n : ℝ) + r ≠ 0 := by linarith
  unfold vernierWeight
  split_ifs with h
  · unfold orbitProposal vernierCondPriorR
    field_simp [hQ_ne, hn_pos.ne', hn1_pos.ne', hnr_ne]
    ring
  · simp

end Pandora.Vernier
