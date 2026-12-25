import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Pandora.Defs

/-!
# Sampling and Overlap Geometry Helpers for Pandora 2

This module formalises three self-contained helper results used in the Pandora 2
sampling and eclipse-overlap code:

1. **Kipping (2013) quadratic limb-darkening transform** (`sampling.py:274-281`,
   `Pandora.kippingLD`): mapping into the physical triangle, explicit two-sided
   inverse, exact partial derivatives, and Jacobian determinant `-1` (area-preserving).
2. **Horvitz–Thompson unbiased thinning** (`sampling.py:764-785`, `_thin`):
   inclusion probability bounds, single-draw and finite-sum unbiasedness, and
   deterministic preservation of weights above the threshold `c`.
3. **Circle–circle overlap lens centroid identity** (`eclipse.py:89-92`):
   equality of shared half-chord squares along the radical line and cancellation
   of the circular-segment first moments yielding `s = d * A_m / (A_p + A_m)`.
-/

namespace Pandora.Sampling

/-! ## 1. Kipping (2013) quadratic limb-darkening transform -/

/-- Inverse Kipping (2013) quadratic limb-darkening map `(u₁, u₂) ↦ (q₁, q₂)`
(`sampling.py:274-281`). -/
noncomputable def kippingLDInv (u1 u2 : ℝ) : ℝ × ℝ :=
  ((u1 + u2) ^ 2, u1 / (2 * (u1 + u2)))

/-- Explicit `2 × 2` Jacobian matrix of `Pandora.kippingLD` at `(q₁, q₂)`. -/
noncomputable def kippingLDJacobian (q1 q2 : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  ![![q2 / Real.sqrt q1, 2 * Real.sqrt q1],
    ![(1 - 2 * q2) / (2 * Real.sqrt q1), -2 * Real.sqrt q1]]

/-- Images of `[0, 1]²` under `Pandora.kippingLD` satisfy the physical quadratic
limb-darkening triangle inequalities `0 ≤ u₁`, `u₁ + u₂ ≤ 1`, `0 ≤ u₁ + 2 u₂`,
and `0 ≤ u₁ + u₂`. -/
theorem kippingLD_mem_physical_triangle {q1 q2 : ℝ}
    (hq1_lo : 0 ≤ q1) (hq1_hi : q1 ≤ 1) (hq2_lo : 0 ≤ q2) (hq2_hi : q2 ≤ 1) :
    0 ≤ (kippingLD q1 q2).1 ∧
    (kippingLD q1 q2).1 + (kippingLD q1 q2).2 ≤ 1 ∧
    0 ≤ (kippingLD q1 q2).1 + 2 * (kippingLD q1 q2).2 ∧
    0 ≤ (kippingLD q1 q2).1 + (kippingLD q1 q2).2 := by
  have hs_nonneg : 0 ≤ Real.sqrt q1 := Real.sqrt_nonneg q1
  have hs_le : Real.sqrt q1 ≤ 1 := Real.sqrt_le_one.mpr hq1_hi
  have _ := hq1_lo
  simp only [kippingLD]
  refine ⟨?_, ?_, ?_, ?_⟩
  · positivity
  · linarith
  · nlinarith
  · linarith

/-- Left-inverse property of `kippingLDInv` on `(0, 1] × [0, 1]`. -/
theorem kippingLDInv_kippingLD {q1 q2 : ℝ}
    (hq1_pos : 0 < q1) (hq1_hi : q1 ≤ 1) (hq2_lo : 0 ≤ q2) (hq2_hi : q2 ≤ 1) :
    kippingLDInv (kippingLD q1 q2).1 (kippingLD q1 q2).2 = (q1, q2) := by
  have _ := hq1_hi
  have _ := hq2_lo
  have _ := hq2_hi
  have hs_ne : Real.sqrt q1 ≠ 0 := (Real.sqrt_pos.mpr hq1_pos).ne'
  simp only [kippingLD, kippingLDInv]
  have hsum : 2 * Real.sqrt q1 * q2 + Real.sqrt q1 * (1 - 2 * q2) = Real.sqrt q1 := by ring
  rw [hsum, Real.sq_sqrt hq1_pos.le]
  ext
  · rfl
  · field_simp [hs_ne]

/-- Right-inverse property of `kippingLDInv` on the physical limb-darkening triangle
excluding the origin, together with membership of the preimage in `(0, 1] × [0, 1]`. -/
theorem kippingLD_kippingLDInv {u1 u2 : ℝ}
    (hu1 : 0 ≤ u1) (hsum_pos : 0 < u1 + u2) (hsum_le : u1 + u2 ≤ 1)
    (hdisc : 0 ≤ u1 + 2 * u2) :
    kippingLD (kippingLDInv u1 u2).1 (kippingLDInv u1 u2).2 = (u1, u2) ∧
    0 < (kippingLDInv u1 u2).1 ∧ (kippingLDInv u1 u2).1 ≤ 1 ∧
    0 ≤ (kippingLDInv u1 u2).2 ∧ (kippingLDInv u1 u2).2 ≤ 1 := by
  have hsum_ne : u1 + u2 ≠ 0 := hsum_pos.ne'
  have hdenom_pos : 0 < 2 * (u1 + u2) := by linarith
  simp only [kippingLD, kippingLDInv]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [Real.sqrt_sq hsum_pos.le]
    ext
    · field_simp [hsum_ne]
    · field_simp [hsum_ne]
      ring
  · positivity
  · nlinarith
  · exact div_nonneg hu1 hdenom_pos.le
  · rw [div_le_one hdenom_pos]
    linarith

/-- Exact partial derivatives of `Pandora.kippingLD` for `0 < q₁` match the entries of
`kippingLDJacobian`, whose determinant is `-1` (so `|det J| = 1`, area-preserving). -/
theorem kippingLD_jacobian_det {q1 q2 : ℝ} (hq1_pos : 0 < q1) :
    HasDerivAt (fun x => (kippingLD x q2).1) (kippingLDJacobian q1 q2 0 0) q1 ∧
    HasDerivAt (fun y => (kippingLD q1 y).1) (kippingLDJacobian q1 q2 0 1) q2 ∧
    HasDerivAt (fun x => (kippingLD x q2).2) (kippingLDJacobian q1 q2 1 0) q1 ∧
    HasDerivAt (fun y => (kippingLD q1 y).2) (kippingLDJacobian q1 q2 1 1) q2 ∧
    (kippingLDJacobian q1 q2).det = -1 ∧
    |(kippingLDJacobian q1 q2).det| = 1 := by
  have hq1_ne : q1 ≠ 0 := hq1_pos.ne'
  have hs_ne : Real.sqrt q1 ≠ 0 := (Real.sqrt_pos.mpr hq1_pos).ne'
  have hsqrt : HasDerivAt Real.sqrt (1 / (2 * Real.sqrt q1)) q1 :=
    Real.hasDerivAt_sqrt hq1_ne
  have hdet : (kippingLDJacobian q1 q2).det = -1 := by
    rw [Matrix.det_fin_two]
    simp only [kippingLDJacobian, Matrix.cons_val_zero, Matrix.cons_val_one]
    field_simp [hs_ne]
    ring
  refine ⟨?_, ?_, ?_, ?_, hdet, ?_⟩
  · have h := (hsqrt.const_mul (2 : ℝ)).mul_const q2
    have hval : 2 * (1 / (2 * Real.sqrt q1)) * q2 = kippingLDJacobian q1 q2 0 0 := by
      simp only [kippingLDJacobian, Matrix.cons_val_zero]
      field_simp [hs_ne]
    simpa only [kippingLD, hval] using h
  · have h := (hasDerivAt_id q2).const_mul (2 * Real.sqrt q1)
    have hval : 2 * Real.sqrt q1 * 1 = kippingLDJacobian q1 q2 0 1 := by
      simp only [kippingLDJacobian, Matrix.cons_val_zero, Matrix.cons_val_one, mul_one]
    simpa only [kippingLD, hval, id_eq] using h
  · have h := hsqrt.mul_const (1 - 2 * q2)
    have hval : 1 / (2 * Real.sqrt q1) * (1 - 2 * q2) = kippingLDJacobian q1 q2 1 0 := by
      simp only [kippingLDJacobian, Matrix.cons_val_one, Matrix.cons_val_zero]
      ring
    simpa only [kippingLD, hval] using h
  · have hlin : HasDerivAt (fun y : ℝ => 1 - 2 * y) (-2) q2 := by
      have h := HasDerivAt.const_sub (1 : ℝ) ((hasDerivAt_id q2).const_mul (2 : ℝ))
      simpa only [id_eq, mul_one] using h
    have h := hlin.const_mul (Real.sqrt q1)
    have hval : Real.sqrt q1 * (-2) = kippingLDJacobian q1 q2 1 1 := by
      simp only [kippingLDJacobian, Matrix.cons_val_one, Matrix.cons_val_zero]
      ring
    simpa only [kippingLD, hval] using h
  · rw [hdet]
    norm_num

/-! ## 2. Horvitz–Thompson unbiased thinning -/

/-- Horvitz–Thompson inclusion probability `min(1, w / c)` (`sampling.py:764-785`). -/
noncomputable def htProb (c w : ℝ) : ℝ :=
  min 1 (w / c)

/-- Horvitz–Thompson adjusted weight `w / p(c, w)` (`sampling.py:764-785`). -/
noncomputable def htWeight (c w : ℝ) : ℝ :=
  w / htProb c w

/-- For positive threshold `c` and positive weight `w`, the inclusion probability lies
in `(0, 1]`. -/
theorem htProb_pos {c w : ℝ} (hc : 0 < c) (hw : 0 < w) :
    0 < htProb c w ∧ htProb c w ≤ 1 := by
  refine ⟨?_, min_le_left _ _⟩
  exact lt_min zero_lt_one (div_pos hw hc)

/-- Single-draw unbiasedness: `p * (w / p) = w` for `0 < c` and `0 < w`. -/
theorem ht_single_unbiased {c w : ℝ} (hc : 0 < c) (hw : 0 < w) :
    htProb c w * htWeight c w = w := by
  have hp_ne : htProb c w ≠ 0 := (htProb_pos hc hw).1.ne'
  simp only [htWeight]
  exact mul_div_cancel₀ w hp_ne

/-- Expectation unbiasedness over any finite set `S` of positive weights. -/
theorem ht_expectation_unbiased {ι : Type*} (S : Finset ι) (w g : ι → ℝ) {c : ℝ}
    (hc : 0 < c) (hw : ∀ i ∈ S, 0 < w i) :
    ∑ i ∈ S, htProb c (w i) * (htWeight c (w i) * g i) = ∑ i ∈ S, w i * g i := by
  refine Finset.sum_congr rfl ?_
  intro i hi
  rw [← mul_assoc, ht_single_unbiased hc (hw i hi)]

/-- Deterministic preservation of large weights: whenever `0 < c ≤ w`, the inclusion
probability is `1` and the adjusted weight equals `w`. -/
theorem ht_large_weight {c w : ℝ} (hc : 0 < c) (hcw : c ≤ w) :
    htProb c w = 1 ∧ htWeight c w = w := by
  have hdiv : 1 ≤ w / c := (one_le_div hc).mpr hcw
  have hp : htProb c w = 1 := min_eq_left hdiv
  exact ⟨hp, by simp [htWeight, hp]⟩

/-! ## 3. Circle–circle overlap lens centroid identity -/

/-- Radical-line identity: for two circles of radii `rP, rM` separated by `d ≠ 0`,
with `a = (d² + rP² - rM²) / (2 d)` and `b = d - a`, both circular segments share
the exact same squared half-chord `rP² - a² = rM² - b²`. -/
theorem radical_line_half_chord_eq {d rP rM : ℝ} (hd : d ≠ 0) :
    let a := (d ^ 2 + rP ^ 2 - rM ^ 2) / (2 * d)
    let b := d - a
    rP ^ 2 - a ^ 2 = rM ^ 2 - b ^ 2 := by
  dsimp only
  field_simp [hd]
  ring

/-- Lens centroid identity (`eclipse.py:89-92`): because both circular segments share
the same half-chord `h`, the `± (2/3) h³` segment first moments cancel about the planet
centre, giving total first moment `A_m * d`, centroid offset `s = d * A_m / (A_p + A_m)`
from the planet centre, and `s - d = -d * A_p / (A_p + A_m)` from the moon centre. -/
theorem lens_centroid_eq {d Ap Am h : ℝ} (hA : 0 < Ap + Am) :
    let Mp := (2 / 3 : ℝ) * h ^ 3
    let Mm := Am * d - (2 / 3 : ℝ) * h ^ 3
    let s := d * Am / (Ap + Am)
    Mp + Mm = Am * d ∧
    s = (Mp + Mm) / (Ap + Am) ∧
    s - d = -d * Ap / (Ap + Am) := by
  have hA_ne : Ap + Am ≠ 0 := hA.ne'
  dsimp only
  refine ⟨by ring, ?_, ?_⟩
  · field_simp [hA_ne]
    ring
  · field_simp [hA_ne]
    ring

end Pandora.Sampling
