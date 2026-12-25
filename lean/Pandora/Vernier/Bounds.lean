import Pandora.Defs
import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Finset.Interval
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Vernier Orbit-Count Bounds and Contact-Period Lower Bound

Formalises:
1. Orbit-count interval coverage `n ∈ [⌊P_{B,min} / P_max⌋, ⌈P_{B,max} / P_lo⌉]`
   (App. A.3, `sampling.py:588-589`).
2. Contact-period exact inversion, box monotonicity, and periapse separation lower bound
   including the `0.6` safety-factor corollary (App. A.3, `reparam.py:35-40`, `kernel.py:166-184`).
-/

namespace Pandora.Vernier

/-! ### Orbit-count bounds coverage (App. A.3, `sampling.py:588-589`) -/

/-- The lower orbit-count bound is at least `1` when `P_max ≤ P_{B,min}`. -/
theorem nMin_pos {P_max PB_min : ℝ} (hPmax : 0 < P_max) (hLe : P_max ≤ PB_min) :
    1 ≤ Nat.floor (PB_min / P_max) := by
  exact Nat.le_floor (by simpa using (one_le_div hPmax).mpr hLe)

/-- The lower orbit-count bound does not exceed the upper orbit-count bound. -/
theorem bounds_le {P_lo P_max PB_min PB_max : ℝ}
    (hPlo : 0 < P_lo) (hPlt : P_lo < P_max) (hPBmin : P_max ≤ PB_min) (hPBle : PB_min ≤ PB_max) :
    Nat.floor (PB_min / P_max) ≤ Nat.ceil (PB_max / P_lo) := by
  have hPmax : 0 < P_max := hPlo.trans hPlt
  have h1 : (Nat.floor (PB_min / P_max) : ℝ) ≤ PB_min / P_max :=
    Nat.floor_le (div_nonneg (hPmax.le.trans hPBmin) hPmax.le)
  have h2 : PB_min / P_max ≤ PB_max / P_lo :=
    div_le_div₀ (hPmax.le.trans (hPBmin.trans hPBle)) hPBle hPlo hPlt.le
  have h3 : PB_max / P_lo ≤ (Nat.ceil (PB_max / P_lo) : ℝ) := Nat.le_ceil _
  exact_mod_cast (h1.trans (h2.trans h3))

/-- Any `(P_s, P_B)` in the box has orbit count `vernierN P_B P_s` in `[n_min, n_max]`. -/
theorem orbitCount_mem_Icc {P_lo Ps P_max PB_min PB PB_max : ℝ}
    (hPlo : 0 < P_lo) (hPsLo : P_lo ≤ Ps) (hPsHi : Ps ≤ P_max)
    (hPmaxPB : P_max ≤ PB_min) (hPBLo : PB_min ≤ PB) (hPBHi : PB ≤ PB_max) :
    vernierN PB Ps ∈ Finset.Icc (Nat.floor (PB_min / P_max)) (Nat.ceil (PB_max / P_lo)) := by
  have hPs : 0 < Ps := hPlo.trans_le hPsLo
  have hPmax : 0 < P_max := hPs.trans_le hPsHi
  have hPB : 0 < PB := hPmax.trans_le (hPmaxPB.trans hPBLo)
  simp only [Finset.mem_Icc, vernierN]
  constructor
  · apply Nat.floor_mono
    exact div_le_div₀ hPB.le hPBLo hPs hPsHi
  · have h1 : (Nat.floor (PB / Ps) : ℝ) ≤ PB / Ps := Nat.floor_le (div_nonneg hPB.le hPs.le)
    have h2 : PB / Ps ≤ PB_max / P_lo := div_le_div₀ (hPB.le.trans hPBHi) hPBHi hPlo hPsLo
    have h3 : PB_max / P_lo ≤ (Nat.ceil (PB_max / P_lo) : ℝ) := Nat.le_ceil _
    exact_mod_cast (h1.trans (h2.trans h3))

/-! ### Contact-period lower bound (App. A.3, `reparam.py:35-40`, `kernel.py:166-184`) -/

/-- Evaluating Kepler's semi-major axis at the contact period returns `rSum`. -/
theorem keplerSemiMajor_contactPeriod {G DAY Rstar rSum Mtot : ℝ}
    (hG : 0 < G) (hDAY : 0 < DAY) (hRstar : 0 < Rstar) (hrSum : 0 < rSum) (hMtot : 0 < Mtot) :
    keplerSemiMajor G DAY Rstar Mtot (contactPeriod G DAY Rstar rSum Mtot) = rSum := by
  simp only [keplerSemiMajor, contactPeriod]
  have hpi : 0 < Real.pi := Real.pi_pos
  have hinner : 0 ≤ (rSum * Rstar) ^ 3 / (G * Mtot) := by positivity
  have hfrac :
      (2 * Real.pi * Real.sqrt ((rSum * Rstar) ^ 3 / (G * Mtot)) / DAY) * DAY / (2 * Real.pi) =
        Real.sqrt ((rSum * Rstar) ^ 3 / (G * Mtot)) := by
    field_simp
  rw [hfrac, Real.sq_sqrt hinner]
  have hprod : G * Mtot * ((rSum * Rstar) ^ 3 / (G * Mtot)) = (rSum * Rstar) ^ 3 := by
    field_simp
  rw [hprod]
  have hpow : ((rSum * Rstar) ^ 3) ^ ((1 : ℝ) / 3) = rSum * Rstar := by
    rw [← Real.rpow_natCast (rSum * Rstar) 3, ← Real.rpow_mul (by positivity)]
    norm_num
  rw [hpow]
  field_simp

/-- The contact period is minimised at the corner `(R_min, rSum_min, M_max)` of the box. -/
theorem contactPeriod_mono_box {G DAY R_min Rstar rSum_min rSum Mtot M_max : ℝ}
    (hG : 0 < G) (hDAY : 0 < DAY)
    (hRmin : 0 < R_min) (hRle : R_min ≤ Rstar)
    (hrMin : 0 < rSum_min) (hrLe : rSum_min ≤ rSum)
    (hMtot : 0 < Mtot) (hMle : Mtot ≤ M_max) :
    contactPeriod G DAY R_min rSum_min M_max ≤ contactPeriod G DAY Rstar rSum Mtot := by
  simp only [contactPeriod]
  have hpi : 0 < Real.pi := Real.pi_pos
  apply div_le_div_of_nonneg_right _ hDAY.le
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  apply Real.sqrt_le_sqrt
  have hnum : (rSum_min * R_min) ^ 3 ≤ (rSum * Rstar) ^ 3 := by
    exact pow_le_pow_left₀ (by positivity)
      (mul_le_mul hrLe hRle hRmin.le (hrMin.le.trans hrLe)) 3
  have hRstar : 0 < Rstar := hRmin.trans_le hRle
  have hrSum : 0 < rSum := hrMin.trans_le hrLe
  have hden : G * Mtot ≤ G * M_max := mul_le_mul_of_nonneg_left hMle hG.le
  exact div_le_div₀ (by positivity) hnum (by positivity) hden

private lemma keplerSemiMajor_strictMono_period {G DAY Rstar Mtot P1 P2 : ℝ}
    (hG : 0 < G) (hDAY : 0 < DAY) (hRstar : 0 < Rstar) (hMtot : 0 < Mtot)
    (hP1 : 0 < P1) (hLt : P1 < P2) :
    keplerSemiMajor G DAY Rstar Mtot P1 < keplerSemiMajor G DAY Rstar Mtot P2 := by
  simp only [keplerSemiMajor]
  have hpi : 0 < Real.pi := Real.pi_pos
  have hP2 : 0 < P2 := hP1.trans hLt
  apply div_lt_div_of_pos_right _ hRstar
  apply Real.rpow_lt_rpow (by positivity) _ (by norm_num : (0 : ℝ) < (1 : ℝ) / 3)
  apply mul_lt_mul_of_pos_left _ (by positivity)
  apply sq_lt_sq'
  · have : 0 < P1 * DAY / (2 * Real.pi) := by positivity
    have : 0 < P2 * DAY / (2 * Real.pi) := by positivity
    linarith
  · exact div_lt_div_of_pos_right (mul_lt_mul_of_pos_right hLt hDAY) (by positivity)

/-- Periods strictly below the box-minimum contact period violate periapse separation. -/
theorem keplerSemiMajor_lt_contact_of_lt {G DAY R_min Rstar rSum_min rSum Mtot M_max Ps eS : ℝ}
    (hG : 0 < G) (hDAY : 0 < DAY)
    (hRmin : 0 < R_min) (hRle : R_min ≤ Rstar)
    (hrMin : 0 < rSum_min) (hrLe : rSum_min ≤ rSum)
    (hMtot : 0 < Mtot) (hMle : Mtot ≤ M_max)
    (he0 : 0 ≤ eS) (hPs : 0 < Ps)
    (hPsLt : Ps < contactPeriod G DAY R_min rSum_min M_max) :
    keplerSemiMajor G DAY Rstar Mtot Ps * (1 - eS) < rSum := by
  have hRstar : 0 < Rstar := hRmin.trans_le hRle
  have hrSum : 0 < rSum := hrMin.trans_le hrLe
  have hPcontact : Ps < contactPeriod G DAY Rstar rSum Mtot :=
    hPsLt.trans_le (contactPeriod_mono_box hG hDAY hRmin hRle hrMin hrLe hMtot hMle)
  have haLt : keplerSemiMajor G DAY Rstar Mtot Ps < rSum := by
    calc keplerSemiMajor G DAY Rstar Mtot Ps
        < keplerSemiMajor G DAY Rstar Mtot (contactPeriod G DAY Rstar rSum Mtot) :=
          keplerSemiMajor_strictMono_period hG hDAY hRstar hMtot hPs hPcontact
      _ = rSum := keplerSemiMajor_contactPeriod hG hDAY hRstar hrSum hMtot
  have haPos : 0 ≤ keplerSemiMajor G DAY Rstar Mtot Ps := by
    simp only [keplerSemiMajor]
    positivity
  have hmul : keplerSemiMajor G DAY Rstar Mtot Ps * (1 - eS) ≤
      keplerSemiMajor G DAY Rstar Mtot Ps := by
    nlinarith
  exact hmul.trans_lt haLt

/-- Corollary for the `0.6` safety factor applied to the box-minimum contact period. -/
theorem keplerSemiMajor_lt_contact_of_lt_three_fifths
    {G DAY R_min Rstar rSum_min rSum Mtot M_max Ps eS : ℝ}
    (hG : 0 < G) (hDAY : 0 < DAY)
    (hRmin : 0 < R_min) (hRle : R_min ≤ Rstar)
    (hrMin : 0 < rSum_min) (hrLe : rSum_min ≤ rSum)
    (hMtot : 0 < Mtot) (hMle : Mtot ≤ M_max)
    (he0 : 0 ≤ eS) (hPs : 0 < Ps)
    (hPsLt : Ps < (3 / 5 : ℝ) * contactPeriod G DAY R_min rSum_min M_max) :
    keplerSemiMajor G DAY Rstar Mtot Ps * (1 - eS) < rSum := by
  have hMmax : 0 < M_max := hMtot.trans_le hMle
  have hPpos : 0 < contactPeriod G DAY R_min rSum_min M_max := by
    simp only [contactPeriod]
    have hpi : 0 < Real.pi := Real.pi_pos
    positivity
  exact keplerSemiMajor_lt_contact_of_lt hG hDAY hRmin hRle hrMin hrLe hMtot hMle he0 hPs
    (by linarith)

end Pandora.Vernier
