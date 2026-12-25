import Pandora.Defs
import Mathlib.Tactic

/-!
# Orbit-Culling and Mutual-Eclipse Bounds

Formalises the sky-plane projection norm bounds, orbit-culling soundness,
binary-search time-window equivalence, and mutual-eclipse impossibility bounds
from Pandora 2 (Paper App. C.2, Eqs. (C.1)–(C.3); `ellipse.py`, `kernel.py`,
`eclipse.py`).
-/

namespace Pandora.Forward

/-- Exact squared sky-plane norm of the circular orbital projection vector
(`ellipse.py:25-26`). -/
theorem circSkyVec_norm_sq (Ω i θ : ℝ) :
    (circSkyVec Ω i θ).1 ^ 2 + (circSkyVec Ω i θ).2 ^ 2 =
      Real.cos θ ^ 2 + Real.sin θ ^ 2 * Real.cos i ^ 2 := by
  unfold circSkyVec
  linear_combination (Real.cos θ ^ 2 + Real.sin θ ^ 2 * Real.cos i ^ 2) *
    (Real.cos_sq_add_sin_sq Ω)

/-- Upper bound `‖circSkyVec Ω i θ‖² ≤ 1`. -/
theorem circSkyVec_norm_sq_le_one (Ω i θ : ℝ) :
    (circSkyVec Ω i θ).1 ^ 2 + (circSkyVec Ω i θ).2 ^ 2 ≤ 1 := by
  rw [circSkyVec_norm_sq]
  nlinarith [Real.sin_sq_add_cos_sq i, Real.sin_sq_add_cos_sq θ,
    sq_nonneg (Real.sin θ), sq_nonneg (Real.sin i)]

/-- Lower bound `cos² i ≤ ‖circSkyVec Ω i θ‖²`. -/
theorem circSkyVec_norm_sq_ge_cos_sq (Ω i θ : ℝ) :
    Real.cos i ^ 2 ≤ (circSkyVec Ω i θ).1 ^ 2 + (circSkyVec Ω i θ).2 ^ 2 := by
  rw [circSkyVec_norm_sq]
  nlinarith [Real.sin_sq_add_cos_sq i, Real.sin_sq_add_cos_sq θ,
    sq_nonneg (Real.cos θ), sq_nonneg (Real.sin i)]

/-- In-plane eccentric radius squared identity: `X² + Y² = (1 - e cos E)²`. -/
theorem eccSkyVec_norm_sq {e : ℝ} (he0 : 0 ≤ e) (he1 : e < 1) (E : ℝ) :
    let X := Real.cos E - e
    let Y := Real.sqrt (1 - e ^ 2) * Real.sin E
    X ^ 2 + Y ^ 2 = (1 - e * Real.cos E) ^ 2 := by
  dsimp only
  have h1 : 0 ≤ 1 - e ^ 2 := by nlinarith
  rw [mul_pow, Real.sq_sqrt h1]
  nlinarith [Real.sin_sq_add_cos_sq E]

/-- Exact squared sky-plane norm of `eccSkyVec` in terms of the argument-of-periapsis-rotated
in-plane coordinates (`ellipse.py:746-749`, `ellipse.py:879-882`). -/
theorem eccSkyVec_norm_sq_eq (Ω ω i e E : ℝ) :
    let X := Real.cos E - e
    let Y := Real.sqrt (1 - e ^ 2) * Real.sin E
    let c := Real.cos ω * X - Real.sin ω * Y
    let s := Real.sin ω * X + Real.cos ω * Y
    (eccSkyVec Ω ω i e E).1 ^ 2 + (eccSkyVec Ω ω i e E).2 ^ 2 =
      c ^ 2 + s ^ 2 * Real.cos i ^ 2 := by
  dsimp only [eccSkyVec, orbitAxes]
  linear_combination
    ((Real.cos ω * (Real.cos E - e) - Real.sin ω * (Real.sqrt (1 - e ^ 2) * Real.sin E)) ^ 2 +
     (Real.sin ω * (Real.cos E - e) + Real.cos ω * (Real.sqrt (1 - e ^ 2) * Real.sin E)) ^ 2 *
       Real.cos i ^ 2) * (Real.cos_sq_add_sin_sq Ω)

private lemma rot_norm_sq (ω X Y : ℝ) :
    (Real.cos ω * X - Real.sin ω * Y) ^ 2 + (Real.sin ω * X + Real.cos ω * Y) ^ 2 =
      X ^ 2 + Y ^ 2 := by
  linear_combination (X ^ 2 + Y ^ 2) * (Real.cos_sq_add_sin_sq ω)

/-- Upper bound `‖eccSkyVec Ω ω i e E‖² ≤ (1 - e cos E)²`. -/
theorem eccSkyVec_norm_sq_le (Ω ω i : ℝ) {e : ℝ} (he0 : 0 ≤ e) (he1 : e < 1) (E : ℝ) :
    (eccSkyVec Ω ω i e E).1 ^ 2 + (eccSkyVec Ω ω i e E).2 ^ 2 ≤
      (1 - e * Real.cos E) ^ 2 := by
  rw [eccSkyVec_norm_sq_eq]
  have hrot := rot_norm_sq ω (Real.cos E - e) (Real.sqrt (1 - e ^ 2) * Real.sin E)
  have hecc := eccSkyVec_norm_sq he0 he1 E
  dsimp only at hecc ⊢
  nlinarith [Real.sin_sq_add_cos_sq i,
    sq_nonneg (Real.sin ω * (Real.cos E - e) +
      Real.cos ω * (Real.sqrt (1 - e ^ 2) * Real.sin E)),
    sq_nonneg (Real.sin i)]

/-- Upper bound `‖eccSkyVec Ω ω i e E‖² ≤ (1 + e)²`. -/
theorem eccSkyVec_norm_sq_le_one_add_sq (Ω ω i : ℝ) {e : ℝ} (he0 : 0 ≤ e) (he1 : e < 1) (E : ℝ) :
    (eccSkyVec Ω ω i e E).1 ^ 2 + (eccSkyVec Ω ω i e E).2 ^ 2 ≤ (1 + e) ^ 2 := by
  have h1 := eccSkyVec_norm_sq_le Ω ω i he0 he1 E
  have hcos_lo : -1 ≤ Real.cos E := Real.neg_one_le_cos E
  have hcos_hi : Real.cos E ≤ 1 := Real.cos_le_one E
  have hlo : 0 ≤ 1 - e * Real.cos E := by nlinarith
  have hhi : 1 - e * Real.cos E ≤ 1 + e := by nlinarith
  have hle : (1 - e * Real.cos E) ^ 2 ≤ (1 + e) ^ 2 := by nlinarith
  exact le_trans h1 hle

/-- Lower bound `cos² i · (1 - e cos E)² ≤ ‖eccSkyVec Ω ω i e E‖²`. -/
theorem eccSkyVec_norm_sq_ge (Ω ω i : ℝ) {e : ℝ} (he0 : 0 ≤ e) (he1 : e < 1) (E : ℝ) :
    Real.cos i ^ 2 * (1 - e * Real.cos E) ^ 2 ≤
      (eccSkyVec Ω ω i e E).1 ^ 2 + (eccSkyVec Ω ω i e E).2 ^ 2 := by
  rw [eccSkyVec_norm_sq_eq]
  have hrot := rot_norm_sq ω (Real.cos E - e) (Real.sqrt (1 - e ^ 2) * Real.sin E)
  have hecc := eccSkyVec_norm_sq he0 he1 E
  dsimp only at hecc ⊢
  nlinarith [Real.sin_sq_add_cos_sq i,
    sq_nonneg (Real.cos ω * (Real.cos E - e) -
      Real.sin ω * (Real.sqrt (1 - e ^ 2) * Real.sin E)),
    sq_nonneg (Real.sin i)]

/-- Lower bound `(1 - e)² · cos² i ≤ ‖eccSkyVec Ω ω i e E‖²`. -/
theorem eccSkyVec_norm_sq_ge_one_sub_sq_cos_sq (Ω ω i : ℝ) {e : ℝ} (he0 : 0 ≤ e) (he1 : e < 1)
    (E : ℝ) :
    (1 - e) ^ 2 * Real.cos i ^ 2 ≤
      (eccSkyVec Ω ω i e E).1 ^ 2 + (eccSkyVec Ω ω i e E).2 ^ 2 := by
  have h1 := eccSkyVec_norm_sq_ge Ω ω i he0 he1 E
  have hcos_hi : Real.cos E ≤ 1 := Real.cos_le_one E
  have hlo : 0 ≤ 1 - e := by linarith
  have hhi : 1 - e ≤ 1 - e * Real.cos E := by nlinarith
  have hle : (1 - e) ^ 2 ≤ (1 - e * Real.cos E) ^ 2 := by nlinarith
  nlinarith [sq_nonneg (Real.cos i)]

private lemma out_of_transit_of_bound {r rOther aS eS a xB bB s : ℝ}
    (ha0 : 0 ≤ a) (ha_le : a ≤ aS) (heS0 : 0 ≤ eS) (hr : 0 ≤ r)
    (hrmax : r ≤ max r rOther) (hs : |s| ≤ 1 + eS)
    (hcull : 1 + max r rOther + aS * (1 + eS) ≤ |xB|) :
    (1 + r) ^ 2 ≤ (s * a + xB) ^ 2 + bB ^ 2 := by
  have hsa : |s * a| ≤ aS * (1 + eS) := by
    rw [abs_mul, abs_of_nonneg ha0]
    nlinarith
  have htri : |xB| - |s * a| ≤ |s * a + xB| := by
    have := abs_add_le (s * a + xB) (-(s * a))
    rw [show s * a + xB + -(s * a) = xB by ring, abs_neg] at this
    linarith
  have hpos : 1 + r ≤ |s * a + xB| := by linarith
  have hsq : (1 + r) ^ 2 ≤ |s * a + xB| ^ 2 := by nlinarith
  rw [sq_abs] at hsq
  nlinarith [sq_nonneg bB]

/-- Planet out-of-transit culling soundness (Paper App. C.2 Eq. (C.1), `kernel.py:263-281`). -/
theorem cullReach_planet_out_of_transit {q aP aM aS eS rP rS xB bB : ℝ} {v : ℝ × ℝ}
    (hq : 0 ≤ q) (haP : aP = aS * q / (1 + q)) (_haM : aM = aS - aP)
    (haS : 0 ≤ aS) (heS0 : 0 ≤ eS) (_heS1 : eS < 1) (hrP : 0 ≤ rP) (_hrS : 0 ≤ rS)
    (hv : v.1 ^ 2 + v.2 ^ 2 ≤ (1 + eS) ^ 2)
    (hcull : cullReach rP rS aS eS ≤ |xB|) :
    (1 + rP) ^ 2 ≤ (-v.1 * aP + xB) ^ 2 + (-v.2 * aP + bB) ^ 2 := by
  have h1q : 0 < 1 + q := by linarith
  have haP0 : 0 ≤ aP := by
    rw [haP]
    exact div_nonneg (mul_nonneg haS hq) h1q.le
  have haP_le : aP ≤ aS := by
    rw [haP, div_le_iff₀ h1q]
    nlinarith
  have hfst : |-v.1| ≤ 1 + eS := by
    rw [abs_neg]
    have hsq : v.1 ^ 2 ≤ (1 + eS) ^ 2 := by nlinarith [sq_nonneg v.2]
    exact abs_le.mpr (abs_le_of_sq_le_sq' hsq (by linarith))
  exact out_of_transit_of_bound (rOther := rS) haP0 haP_le heS0 hrP (le_max_left rP rS) hfst hcull

/-- Moon out-of-transit culling soundness (Paper App. C.2 Eq. (C.1), `kernel.py:263-281`). -/
theorem cullReach_moon_out_of_transit {q aP aM aS eS rP rS xB bB : ℝ} {v : ℝ × ℝ}
    (hq : 0 ≤ q) (haP : aP = aS * q / (1 + q)) (haM : aM = aS - aP)
    (haS : 0 ≤ aS) (heS0 : 0 ≤ eS) (_heS1 : eS < 1) (_hrP : 0 ≤ rP) (hrS : 0 ≤ rS)
    (hv : v.1 ^ 2 + v.2 ^ 2 ≤ (1 + eS) ^ 2)
    (hcull : cullReach rP rS aS eS ≤ |xB|) :
    (1 + rS) ^ 2 ≤ (v.1 * aM + xB) ^ 2 + (v.2 * aM + bB) ^ 2 := by
  have h1q : 0 < 1 + q := by linarith
  have haP0 : 0 ≤ aP := by
    rw [haP]
    exact div_nonneg (mul_nonneg haS hq) h1q.le
  have haP_le : aP ≤ aS := by
    rw [haP, div_le_iff₀ h1q]
    nlinarith
  have haM0 : 0 ≤ aM := by linarith
  have haM_le : aM ≤ aS := by linarith
  have hfst : |v.1| ≤ 1 + eS := by
    have hsq : v.1 ^ 2 ≤ (1 + eS) ^ 2 := by nlinarith [sq_nonneg v.2]
    exact abs_le.mpr (abs_le_of_sq_le_sq' hsq (by linarith))
  have hcull' : 1 + max rS rP + aS * (1 + eS) ≤ |xB| := by
    simpa [cullReach, max_comm] using hcull
  exact out_of_transit_of_bound (rOther := rP) haM0 haM_le heS0 hrS (le_max_left rS rP) hfst hcull'

/-- Planet culling soundness instantiated for circular orbits (`circSkyVec`, `eS = 0`). -/
theorem cullReach_planet_out_of_transit_circ {q aP aM aS rP rS xB bB : ℝ} (Ω i θ : ℝ)
    (hq : 0 ≤ q) (haP : aP = aS * q / (1 + q)) (haM : aM = aS - aP)
    (haS : 0 ≤ aS) (hrP : 0 ≤ rP) (hrS : 0 ≤ rS)
    (hcull : cullReach rP rS aS 0 ≤ |xB|) :
    (1 + rP) ^ 2 ≤
      (-(circSkyVec Ω i θ).1 * aP + xB) ^ 2 + (-(circSkyVec Ω i θ).2 * aP + bB) ^ 2 :=
  cullReach_planet_out_of_transit hq haP haM haS le_rfl zero_lt_one hrP hrS
    (by simpa using circSkyVec_norm_sq_le_one Ω i θ) hcull

/-- Moon culling soundness instantiated for circular orbits (`circSkyVec`, `eS = 0`). -/
theorem cullReach_moon_out_of_transit_circ {q aP aM aS rP rS xB bB : ℝ} (Ω i θ : ℝ)
    (hq : 0 ≤ q) (haP : aP = aS * q / (1 + q)) (haM : aM = aS - aP)
    (haS : 0 ≤ aS) (hrP : 0 ≤ rP) (hrS : 0 ≤ rS)
    (hcull : cullReach rP rS aS 0 ≤ |xB|) :
    (1 + rS) ^ 2 ≤
      ((circSkyVec Ω i θ).1 * aM + xB) ^ 2 + ((circSkyVec Ω i θ).2 * aM + bB) ^ 2 :=
  cullReach_moon_out_of_transit hq haP haM haS le_rfl zero_lt_one hrP hrS
    (by simpa using circSkyVec_norm_sq_le_one Ω i θ) hcull

/-- Planet culling soundness instantiated for eccentric orbits (`eccSkyVec`). -/
theorem cullReach_planet_out_of_transit_ecc {q aP aM aS eS rP rS xB bB : ℝ} (Ω ω i E : ℝ)
    (hq : 0 ≤ q) (haP : aP = aS * q / (1 + q)) (haM : aM = aS - aP)
    (haS : 0 ≤ aS) (heS0 : 0 ≤ eS) (heS1 : eS < 1) (hrP : 0 ≤ rP) (hrS : 0 ≤ rS)
    (hcull : cullReach rP rS aS eS ≤ |xB|) :
    (1 + rP) ^ 2 ≤
      (-(eccSkyVec Ω ω i eS E).1 * aP + xB) ^ 2 + (-(eccSkyVec Ω ω i eS E).2 * aP + bB) ^ 2 :=
  cullReach_planet_out_of_transit hq haP haM haS heS0 heS1 hrP hrS
    (eccSkyVec_norm_sq_le_one_add_sq Ω ω i heS0 heS1 E) hcull

/-- Moon culling soundness instantiated for eccentric orbits (`eccSkyVec`). -/
theorem cullReach_moon_out_of_transit_ecc {q aP aM aS eS rP rS xB bB : ℝ} (Ω ω i E : ℝ)
    (hq : 0 ≤ q) (haP : aP = aS * q / (1 + q)) (haM : aM = aS - aP)
    (haS : 0 ≤ aS) (heS0 : 0 ≤ eS) (heS1 : eS < 1) (hrP : 0 ≤ rP) (hrS : 0 ≤ rS)
    (hcull : cullReach rP rS aS eS ≤ |xB|) :
    (1 + rS) ^ 2 ≤
      ((eccSkyVec Ω ω i eS E).1 * aM + xB) ^ 2 + ((eccSkyVec Ω ω i eS E).2 * aM + bB) ^ 2 :=
  cullReach_moon_out_of_transit hq haP haM haS heS0 heS1 hrP hrS
    (eccSkyVec_norm_sq_le_one_add_sq Ω ω i heS0 heS1 E) hcull

/-- Binary-search time-window equivalence (Paper App. C.2 Eq. (C.2)). -/
theorem binary_search_window_iff {Td t tMidE reach : ℝ} (hTd : 0 < Td) :
    |2 * (t - tMidE) / Td| < reach ↔ |t - tMidE| < reach * (Td / 2) := by
  have hhalf : 0 < Td / 2 := by linarith
  have heq : 2 * (t - tMidE) / Td = (t - tMidE) / (Td / 2) := by field_simp
  rw [heq, abs_div, abs_of_pos hhalf, div_lt_iff₀ hhalf]

/-- Mutual-eclipse impossibility bound for circular orbits (Paper App. C.2 Eq. (C.3),
`eclipse.py:54-71`). -/
theorem eclipse_impossible_circular_sound {aS rP rS : ℝ} (Ω i θ : ℝ)
    (haS : 0 ≤ aS) (hr : 0 ≤ rP + rS) (h : rP + rS < aS * |Real.cos i|) :
    (rP + rS) ^ 2 <
      (aS * (circSkyVec Ω i θ).1) ^ 2 + (aS * (circSkyVec Ω i θ).2) ^ 2 := by
  have hlt : (rP + rS) ^ 2 < aS ^ 2 * Real.cos i ^ 2 := by
    have hnn : 0 ≤ aS * |Real.cos i| := mul_nonneg haS (abs_nonneg _)
    have h1 : (rP + rS) ^ 2 < (aS * |Real.cos i|) ^ 2 := by nlinarith
    rwa [mul_pow, sq_abs] at h1
  have hge : aS ^ 2 * Real.cos i ^ 2 ≤
      aS ^ 2 * ((circSkyVec Ω i θ).1 ^ 2 + (circSkyVec Ω i θ).2 ^ 2) :=
    mul_le_mul_of_nonneg_left (circSkyVec_norm_sq_ge_cos_sq Ω i θ) (sq_nonneg aS)
  have hrhs : (aS * (circSkyVec Ω i θ).1) ^ 2 + (aS * (circSkyVec Ω i θ).2) ^ 2 =
      aS ^ 2 * ((circSkyVec Ω i θ).1 ^ 2 + (circSkyVec Ω i θ).2 ^ 2) := by ring
  linarith

/-- Mutual-eclipse impossibility bound for eccentric orbits (Paper App. C.2 Eq. (C.3),
`eclipse.py:54-71`). -/
theorem eclipse_impossible_eccentric_sound {aS eS rP rS : ℝ} (Ω ω i E : ℝ)
    (haS : 0 ≤ aS) (he0 : 0 ≤ eS) (he1 : eS < 1) (hr : 0 ≤ rP + rS)
    (h : rP + rS < aS * (1 - eS) * |Real.cos i|) :
    (rP + rS) ^ 2 <
      (aS * (eccSkyVec Ω ω i eS E).1) ^ 2 + (aS * (eccSkyVec Ω ω i eS E).2) ^ 2 := by
  have hlt : (rP + rS) ^ 2 < aS ^ 2 * ((1 - eS) ^ 2 * Real.cos i ^ 2) := by
    have hnn : 0 ≤ aS * (1 - eS) * |Real.cos i| :=
      mul_nonneg (mul_nonneg haS (by linarith)) (abs_nonneg _)
    have h1 : (rP + rS) ^ 2 < (aS * (1 - eS) * |Real.cos i|) ^ 2 := by nlinarith
    have h2 : (aS * (1 - eS) * |Real.cos i|) ^ 2 =
        aS ^ 2 * ((1 - eS) ^ 2 * Real.cos i ^ 2) := by
      rw [mul_pow, mul_pow, sq_abs]
      ring
    linarith
  have hge : aS ^ 2 * ((1 - eS) ^ 2 * Real.cos i ^ 2) ≤
      aS ^ 2 * ((eccSkyVec Ω ω i eS E).1 ^ 2 + (eccSkyVec Ω ω i eS E).2 ^ 2) :=
    mul_le_mul_of_nonneg_left (eccSkyVec_norm_sq_ge_one_sub_sq_cos_sq Ω ω i he0 he1 E)
      (sq_nonneg aS)
  have hrhs : (aS * (eccSkyVec Ω ω i eS E).1) ^ 2 + (aS * (eccSkyVec Ω ω i eS E).2) ^ 2 =
      aS ^ 2 * ((eccSkyVec Ω ω i eS E).1 ^ 2 + (eccSkyVec Ω ω i eS E).2 ^ 2) := by ring
  linarith

end Pandora.Forward
