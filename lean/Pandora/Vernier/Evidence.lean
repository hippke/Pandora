import Pandora.Vernier.Weight
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.MeasureTheory.Measure.Lebesgue.EqHaar
import Mathlib.MeasureTheory.Measure.Haar.Unique
import TauCeti.MeasureTheory.Integral.Bochner.WithDensity

/-!
# Vernier Evidence and Posterior Preservation

Formalisation of Paper Section 3, Appendix A.2 Eq. (A.5), and Appendix A.4:
- Periodic phase-shift invariance of integrals on `[0, 1)` under `φ ↦ Int.fract (a - φ)`
- Per-plateau 1D change of variables from `r ∈ [0, 1)` to `P_s ∈ (P_B / (n + 1), P_B / n]`
- Exact evidence preservation `Z' = Z_restricted` and `Z' + F * L_planet = Z_total`
- Measure-theoretic posterior numerator preservation via `withDensity`
- Uniform prior specialisation (`πP = 1 / P_max`, `F = P_lo / P_max`)
- Unweighted period density (`w ≡ 1`, Paper App. A.4)
-/

open MeasureTheory Set

namespace Pandora.Vernier

/-- On `[0, 1)`, the map `φ ↦ Int.fract (a - φ)` equals a piecewise affine involution:
`α - φ` on `[0, α]` and `1 + α - φ` on `(α, 1)`, where `α = Int.fract a`. -/
private lemma fract_sub_eq_of_mem_Ico (a : ℝ) {φ : ℝ} (hφ : φ ∈ Ico (0 : ℝ) 1) :
    Int.fract (a - φ) =
      if φ ≤ Int.fract a then Int.fract a - φ else 1 + Int.fract a - φ := by
  set α := Int.fract a
  have hα0 : 0 ≤ α := Int.fract_nonneg a
  have hα1 : α < 1 := Int.fract_lt_one a
  have ha : a = (⌊a⌋ : ℝ) + α := (Int.floor_add_fract a).symm
  split_ifs with h
  · rw [ha]
    have hEq : (⌊a⌋ : ℝ) + α - φ = (α - φ) + (⌊a⌋ : ℝ) := by ring
    rw [hEq, Int.fract_add_intCast, Int.fract_eq_self]
    exact ⟨by linarith, by linarith [hφ.1]⟩
  · push Not at h
    rw [ha]
    have hEq : (⌊a⌋ : ℝ) + α - φ = (1 + α - φ) + ((⌊a⌋ - 1 : ℤ) : ℝ) := by
      push_cast; ring
    rw [hEq, Int.fract_add_intCast, Int.fract_eq_self]
    exact ⟨by linarith [hφ.2], by linarith⟩

private lemma measurable_fract_sub (a : ℝ) : Measurable (fun φ : ℝ => Int.fract (a - φ)) := by
  have hfloor : Measurable (fun x : ℝ => (⌊x⌋ : ℝ)) :=
    (measurable_from_top (f := (Int.cast : ℤ → ℝ))).comp
      (Monotone.measurable (fun _ _ h => Int.floor_mono h))
  have hfract : Measurable (Int.fract : ℝ → ℝ) := measurable_id.sub hfloor
  exact hfract.comp (measurable_const.sub measurable_id)

/-- The involution `e_a : ℝ → ℝ` agreeing with `φ ↦ Int.fract (a - φ)` on `[0, 1)` and equal
to the identity outside `[0, 1)`. -/
private noncomputable def fractShiftEquiv (a : ℝ) : ℝ ≃ᵐ ℝ where
  toFun φ := if φ ∈ Ico (0 : ℝ) 1 then Int.fract (a - φ) else φ
  invFun φ := if φ ∈ Ico (0 : ℝ) 1 then Int.fract (a - φ) else φ
  left_inv φ := by
    by_cases hφ : φ ∈ Ico (0 : ℝ) 1
    · have hmem : Int.fract (a - φ) ∈ Ico (0 : ℝ) 1 :=
        ⟨Int.fract_nonneg _, Int.fract_lt_one _⟩
      simp only [hφ, hmem, ↓reduceIte]
      have hEq : a - Int.fract (a - φ) = φ + (⌊a - φ⌋ : ℝ) := by
        have := Int.floor_add_fract (a - φ)
        linarith
      rw [hEq, Int.fract_add_intCast, Int.fract_eq_self.mpr hφ]
    · simp only [hφ, ↓reduceIte]
  right_inv φ := by
    by_cases hφ : φ ∈ Ico (0 : ℝ) 1
    · have hmem : Int.fract (a - φ) ∈ Ico (0 : ℝ) 1 :=
        ⟨Int.fract_nonneg _, Int.fract_lt_one _⟩
      simp only [hφ, hmem, ↓reduceIte]
      have hEq : a - Int.fract (a - φ) = φ + (⌊a - φ⌋ : ℝ) := by
        have := Int.floor_add_fract (a - φ)
        linarith
      rw [hEq, Int.fract_add_intCast, Int.fract_eq_self.mpr hφ]
    · simp only [hφ, ↓reduceIte]
  measurable_toFun :=
    Measurable.ite measurableSet_Ico (measurable_fract_sub a) measurable_id
  measurable_invFun :=
    Measurable.ite measurableSet_Ico (measurable_fract_sub a) measurable_id

/-- The involution `fractShiftEquiv a` preserves Lebesgue measure on `ℝ`. -/
private lemma measurePreserving_fractShiftEquiv (a : ℝ) :
    MeasurePreserving (fractShiftEquiv a) volume volume := by
  set α := Int.fract a
  have hα0 : 0 ≤ α := Int.fract_nonneg a
  have hα1 : α < 1 := Int.fract_lt_one a
  refine ⟨(fractShiftEquiv a).measurable, ?_⟩
  ext s hs
  rw [Measure.map_apply (fractShiftEquiv a).measurable hs]
  have hpre : fractShiftEquiv a ⁻¹' s =
      (s ∩ (Ico (0 : ℝ) 1)ᶜ) ∪
        (((fun φ => α - φ) ⁻¹' s) ∩ Icc (0 : ℝ) α) ∪
        (((fun φ => 1 + α - φ) ⁻¹' s) ∩ Ioo α 1) := by
    ext φ
    simp only [mem_preimage, mem_union, mem_inter_iff, mem_compl_iff]
    by_cases hφ : φ ∈ Ico (0 : ℝ) 1
    · have he : fractShiftEquiv a φ = Int.fract (a - φ) := by
        change (if φ ∈ Ico (0 : ℝ) 1 then Int.fract (a - φ) else φ) = _
        exact ite_eq_left hφ
      rw [he, fract_sub_eq_of_mem_Ico a hφ]
      by_cases hle : φ ≤ α
      · have h1 : φ ∈ Icc (0 : ℝ) α := ⟨hφ.1, hle⟩
        have h2 : φ ∉ Ioo α 1 := fun h => by linarith [h.1]
        rw [ite_eq_left hle]
        simp [hφ, h1, h2, α]
      · push Not at hle
        have h1 : φ ∉ Icc (0 : ℝ) α := fun h => by linarith [h.2]
        have h2 : φ ∈ Ioo α 1 := ⟨hle, hφ.2⟩
        rw [ite_eq_right (not_le.mpr hle)]
        simp [hφ, h1, h2, α]
    · have h1 : φ ∉ Icc (0 : ℝ) α := fun h => hφ ⟨h.1, lt_of_le_of_lt h.2 hα1⟩
      have h2 : φ ∉ Ioo α 1 := fun h => hφ ⟨by linarith [h.1], h.2⟩
      have he : fractShiftEquiv a φ = φ := by
        change (if φ ∈ Ico (0 : ℝ) 1 then Int.fract (a - φ) else φ) = _
        exact ite_eq_right hφ
      rw [he]
      simp [hφ, h1, h2]
  have hs_split : s = (s ∩ (Ico (0 : ℝ) 1)ᶜ) ∪ (s ∩ Icc (0 : ℝ) α) ∪ (s ∩ Ioo α 1) := by
    ext φ
    by_cases hφ : φ ∈ Ico (0 : ℝ) 1
    · by_cases hle : φ ≤ α
      · have h1 : φ ∈ Icc (0 : ℝ) α := ⟨hφ.1, hle⟩
        have h2 : φ ∉ Ioo α 1 := fun h => by linarith [h.1]
        simp [hφ, h1, h2]
      · push Not at hle
        have h1 : φ ∉ Icc (0 : ℝ) α := fun h => by linarith [h.2]
        have h2 : φ ∈ Ioo α 1 := ⟨hle, hφ.2⟩
        simp [hφ, h1, h2]
    · have h1 : φ ∉ Icc (0 : ℝ) α := fun h => hφ ⟨h.1, lt_of_le_of_lt h.2 hα1⟩
      have h2 : φ ∉ Ioo α 1 := fun h => hφ ⟨by linarith [h.1], h.2⟩
      simp [hφ, h1, h2]
  have hdisj1 : Disjoint (s ∩ (Ico (0 : ℝ) 1)ᶜ) (((fun φ => α - φ) ⁻¹' s) ∩ Icc (0 : ℝ) α) :=
    disjoint_left.mpr fun φ h1 h2 => h1.2 ⟨h2.2.1, lt_of_le_of_lt h2.2.2 hα1⟩
  have hdisj2 : Disjoint
      ((s ∩ (Ico (0 : ℝ) 1)ᶜ) ∪ (((fun φ => α - φ) ⁻¹' s) ∩ Icc (0 : ℝ) α))
      (((fun φ => 1 + α - φ) ⁻¹' s) ∩ Ioo α 1) := by
    refine disjoint_left.mpr fun φ h1 h2 => ?_
    rcases h1 with h1 | h1
    · exact h1.2 ⟨by linarith [h2.2.1], h2.2.2⟩
    · linarith [h1.2.2, h2.2.1]
  have hdisj1' : Disjoint (s ∩ (Ico (0 : ℝ) 1)ᶜ) (s ∩ Icc (0 : ℝ) α) :=
    disjoint_left.mpr fun φ h1 h2 => h1.2 ⟨h2.2.1, lt_of_le_of_lt h2.2.2 hα1⟩
  have hdisj2' : Disjoint ((s ∩ (Ico (0 : ℝ) 1)ᶜ) ∪ (s ∩ Icc (0 : ℝ) α)) (s ∩ Ioo α 1) := by
    refine disjoint_left.mpr fun φ h1 h2 => ?_
    rcases h1 with h1 | h1
    · exact h1.2 ⟨by linarith [h2.2.1], h2.2.2⟩
    · linarith [h1.2.2, h2.2.1]
  have mp_sub : ∀ c : ℝ, MeasurePreserving (fun φ : ℝ => c - φ) volume volume := fun c => by
    have h := (measurePreserving_add_left volume c).comp (Measure.measurePreserving_neg volume)
    simpa only [Function.comp_def, ← sub_eq_add_neg] using h
  have hm_a : volume (((fun φ => α - φ) ⁻¹' s) ∩ Icc (0 : ℝ) α) = volume (s ∩ Icc (0 : ℝ) α) := by
    have hpre_eq : ((fun φ => α - φ) ⁻¹' s) ∩ Icc (0 : ℝ) α =
        (fun φ => α - φ) ⁻¹' (s ∩ Icc (0 : ℝ) α) := by
      ext φ
      simp only [mem_inter_iff, mem_preimage, mem_Icc]
      constructor <;> intro ⟨hs', h0, h1⟩ <;> exact ⟨hs', by linarith, by linarith⟩
    rw [hpre_eq, (mp_sub α).measure_preimage (hs.inter measurableSet_Icc).nullMeasurableSet]
  have hm_b : volume (((fun φ => 1 + α - φ) ⁻¹' s) ∩ Ioo α 1) = volume (s ∩ Ioo α 1) := by
    have hpre_eq : ((fun φ => 1 + α - φ) ⁻¹' s) ∩ Ioo α 1 =
        (fun φ => 1 + α - φ) ⁻¹' (s ∩ Ioo α 1) := by
      ext φ
      simp only [mem_inter_iff, mem_preimage, mem_Ioo]
      constructor <;> intro ⟨hs', h0, h1⟩ <;> exact ⟨hs', by linarith, by linarith⟩
    rw [hpre_eq, (mp_sub (1 + α)).measure_preimage (hs.inter measurableSet_Ioo).nullMeasurableSet]
  rw [hpre,
    measure_union hdisj2 ((hs.preimage (measurable_const.sub measurable_id)).inter
      measurableSet_Ioo),
    measure_union hdisj1 ((hs.preimage (measurable_const.sub measurable_id)).inter
      measurableSet_Icc),
    hm_a, hm_b]
  conv_rhs => rw [hs_split]
  rw [measure_union hdisj2' (hs.inter measurableSet_Ioo),
    measure_union hdisj1' (hs.inter measurableSet_Icc)]

/-- Periodic phase-shift invariance on `[0, 1)`:
`∫ φ in [0, 1), g (Int.fract (a - φ)) = ∫ τ in [0, 1), g τ` for any `a : ℝ` and `g : ℝ → ℝ`. -/
theorem integral_fract_shift (a : ℝ) (g : ℝ → ℝ) :
    ∫ φ in Set.Ico (0 : ℝ) 1, g (Int.fract (a - φ)) =
      ∫ τ in Set.Ico (0 : ℝ) 1, g τ := by
  have hmp := measurePreserving_fractShiftEquiv a
  have hpre : fractShiftEquiv a ⁻¹' Ico (0 : ℝ) 1 = Ico (0 : ℝ) 1 := by
    ext φ
    simp only [mem_preimage]
    by_cases hφ : φ ∈ Ico (0 : ℝ) 1
    · have he : fractShiftEquiv a φ = Int.fract (a - φ) := by
        change (if φ ∈ Ico (0 : ℝ) 1 then Int.fract (a - φ) else φ) = _
        exact ite_eq_left hφ
      rw [he]
      exact ⟨fun _ => hφ, fun _ => ⟨Int.fract_nonneg _, Int.fract_lt_one _⟩⟩
    · have he : fractShiftEquiv a φ = φ := by
        change (if φ ∈ Ico (0 : ℝ) 1 then Int.fract (a - φ) else φ) = _
        exact ite_eq_right hφ
      rw [he]
  have h := hmp.setIntegral_preimage_emb (fractShiftEquiv a).measurableEmbedding g (Ico (0 : ℝ) 1)
  rw [hpre] at h
  rw [← h]
  refine setIntegral_congr_fun measurableSet_Ico fun φ hφ => ?_
  have he : fractShiftEquiv a φ = Int.fract (a - φ) := by
    change (if φ ∈ Ico (0 : ℝ) 1 then Int.fract (a - φ) else φ) = _
    exact ite_eq_left hφ
  rw [he]

/-- Per-plateau 1D change of variables from `r ∈ [0, 1)` to `P_s ∈ (P_B / (n + 1), P_B / n]`. -/
theorem setIntegral_nativePeriod_plateau {n : ℕ} (hn : 1 ≤ n) {PB : ℝ} (hPB : 0 < PB)
    (h : ℝ → ℝ) :
    ∫ r in Set.Ico (0 : ℝ) 1, (PB / ((n : ℝ) + r) ^ 2) * h (nativePeriod PB n r) =
      ∫ Ps in Set.Ioc (PB / ((n : ℝ) + 1)) (PB / (n : ℝ)), h Ps := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hderiv : ∀ r ∈ Ioo (0 : ℝ) 1,
      HasDerivWithinAt (nativePeriod PB n) (-PB / ((n : ℝ) + r) ^ 2) (Ioo 0 1) r := fun r hr =>
    (hasDerivAt_nativePeriod PB n (by linarith [hr.1])).hasDerivWithinAt
  have hinj : InjOn (nativePeriod PB n) (Ioo (0 : ℝ) 1) := by
    intro r1 hr1 r2 hr2 heq
    unfold nativePeriod at heq
    have h1 : (n : ℝ) + r1 ≠ 0 := by linarith [hr1.1]
    have h2 : (n : ℝ) + r2 ≠ 0 := by linarith [hr2.1]
    field_simp [h1, h2] at heq
    nlinarith [hPB]
  have himg : nativePeriod PB n '' Ioo (0 : ℝ) 1 = Ioo (PB / ((n : ℝ) + 1)) (PB / (n : ℝ)) := by
    ext Ps
    simp only [mem_image, mem_Ioo, nativePeriod]
    constructor
    · rintro ⟨r, ⟨hr0, hr1⟩, rfl⟩
      exact ⟨div_lt_div_of_pos_left hPB (by linarith) (by linarith),
        div_lt_div_of_pos_left hPB hn_pos (by linarith)⟩
    · intro ⟨hlo, hhi⟩
      have hPs_pos : 0 < Ps := lt_trans (div_pos hPB (by linarith)) hlo
      refine ⟨PB / Ps - (n : ℝ), ?_, ?_⟩
      · constructor
        · have : (n : ℝ) < PB / Ps := by
            rw [lt_div_iff₀ hPs_pos]
            have := (lt_div_iff₀ hn_pos).mp hhi
            linarith
          linarith
        · have : PB / Ps < (n : ℝ) + 1 := by
            rw [div_lt_iff₀ hPs_pos]
            have := (div_lt_iff₀ (by linarith : (0 : ℝ) < (n : ℝ) + 1)).mp hlo
            linarith
          linarith
      · have : (n : ℝ) + (PB / Ps - (n : ℝ)) = PB / Ps := by ring
        rw [this]
        field_simp [hPs_pos.ne', hPB.ne']
  have hcov := integral_image_eq_integral_abs_deriv_smul measurableSet_Ioo hderiv hinj h
  rw [himg] at hcov
  rw [integral_Ico_eq_integral_Ioo, integral_Ioc_eq_integral_Ioo, hcov]
  refine setIntegral_congr_fun measurableSet_Ioo fun r hr => ?_
  have hden_pos : (0 : ℝ) < ((n : ℝ) + r) ^ 2 := sq_pos_of_pos (by linarith [hr.1])
  have habs : |-PB / ((n : ℝ) + r) ^ 2| = PB / ((n : ℝ) + r) ^ 2 := by
    rw [neg_div, abs_neg, abs_of_pos (div_pos hPB hden_pos)]
  simp [habs, smul_eq_mul]

/-- The plateau intervals `(P_B / (n + 1), P_B / n]` are pairwise disjoint for distinct `n`. -/
private lemma pairwiseDisjoint_plateaus {PB : ℝ} (hPB : 0 < PB) {s : Set ℕ}
    (hs : ∀ n ∈ s, 1 ≤ n) :
    s.PairwiseDisjoint (fun n : ℕ => Ioc (PB / ((n : ℝ) + 1)) (PB / (n : ℝ))) := by
  intro m hm n hn hmn
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (hs m hm)
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr (hs n hn)
  refine Set.disjoint_left.mpr fun x hx1 hx2 => ?_
  rcases lt_or_gt_of_ne hmn with hlt | hgt
  · have hle : (m : ℝ) + 1 ≤ (n : ℝ) := by exact_mod_cast hlt
    have hdiv : PB / (n : ℝ) ≤ PB / ((m : ℝ) + 1) :=
      div_le_div_of_nonneg_left hPB.le (by linarith) hle
    linarith [hx1.1, hx2.2]
  · have hle : (n : ℝ) + 1 ≤ (m : ℝ) := by exact_mod_cast hgt
    have hdiv : PB / (m : ℝ) ≤ PB / ((n : ℝ) + 1) :=
      div_le_div_of_nonneg_left hPB.le (by linarith) hle
    linarith [hx2.1, hx1.2]

/-- The union of plateau intervals over `nMin ≤ n ≤ nMax` is `(P_B / (nMax + 1), P_B / nMin]`. -/
private lemma biUnion_plateaus {PB : ℝ} (hPB : 0 < PB) {nMin nMax : ℕ}
    (hnMin : 1 ≤ nMin) (hle : nMin ≤ nMax) :
    ⋃ n ∈ Finset.Icc nMin nMax, Ioc (PB / ((n : ℝ) + 1)) (PB / (n : ℝ)) =
      Ioc (PB / ((nMax : ℝ) + 1)) (PB / (nMin : ℝ)) := by
  induction nMax, hle using Nat.le_induction with
  | base =>
    simp
  | succ k hlk ih =>
    have hset : Finset.Icc nMin (k + 1) = insert (k + 1) (Finset.Icc nMin k) := by
      ext m
      simp only [Finset.mem_Icc, Finset.mem_insert]
      omega
    rw [hset, Finset.set_biUnion_insert, ih]
    have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr (hnMin.trans hlk)
    have hnMin_pos : (0 : ℝ) < (nMin : ℝ) := Nat.cast_pos.mpr hnMin
    have h1 : PB / (((k + 1 : ℕ) : ℝ) + 1) ≤ PB / ((k : ℝ) + 1) := by
      apply div_le_div_of_nonneg_left hPB.le (by linarith)
      push_cast; linarith
    have h2 : PB / ((k : ℝ) + 1) ≤ PB / (nMin : ℝ) := by
      apply div_le_div_of_nonneg_left hPB.le hnMin_pos
      have : (nMin : ℝ) ≤ (k : ℝ) := by exact_mod_cast hlk
      linarith
    have hcast : ((k + 1 : ℕ) : ℝ) = (k : ℝ) + 1 := by push_cast; ring
    rw [hcast] at h1 ⊢
    exact Ioc_union_Ioc_eq_Ioc h1 h2

/-- The restricted period range `[P_lo, P_max]` is covered by the plateaus `nMin ≤ n ≤ nMax`. -/
private lemma Icc_subset_plateau_union {P_lo P_max PB_min PB PB_max : ℝ}
    (hP_lo : 0 < P_lo) (hP_lt : P_lo < P_max) (hPB_lo : P_max ≤ PB_min)
    (hPB_min : PB_min ≤ PB) (hPB_max : PB ≤ PB_max) :
    let nMin := Nat.floor (PB_min / P_max)
    let nMax := Nat.ceil (PB_max / P_lo)
    1 ≤ nMin ∧ nMin ≤ nMax ∧
      Icc P_lo P_max ⊆ Ioc (PB / ((nMax : ℝ) + 1)) (PB / (nMin : ℝ)) := by
  intro nMin nMax
  have hP_max : 0 < P_max := lt_trans hP_lo hP_lt
  have hPB_pos : 0 < PB := by linarith
  have hrat_ge : (1 : ℝ) ≤ PB_min / P_max := by
    rw [le_div_iff₀ hP_max]; linarith
  have hnMin : 1 ≤ nMin := Nat.one_le_iff_ne_zero.mpr <| by
    intro h0
    have := (Nat.floor_eq_zero.mp h0)
    linarith
  have hnMin_le_div : (nMin : ℝ) ≤ PB_min / P_max := Nat.floor_le (by linarith)
  have hdiv_le_nMax : PB_max / P_lo ≤ (nMax : ℝ) := Nat.le_ceil _
  have hnMin_le_nMax : nMin ≤ nMax := by
    have h1 : PB_min / P_max ≤ PB_max / P_lo :=
      div_le_div₀ (by linarith) (by linarith) hP_lo hP_lt.le
    exact_mod_cast (hnMin_le_div.trans h1).trans hdiv_le_nMax
  refine ⟨hnMin, hnMin_le_nMax, fun Ps hPs => ?_⟩
  constructor
  · have h1 : PB / P_lo < (nMax : ℝ) + 1 := by
      have : PB / P_lo ≤ PB_max / P_lo := div_le_div_of_nonneg_right hPB_max hP_lo.le
      linarith
    have h2 : PB / ((nMax : ℝ) + 1) < P_lo := by
      rw [div_lt_iff₀ (by positivity)]
      have := (div_lt_iff₀ hP_lo).mp h1
      linarith
    exact lt_of_lt_of_le h2 hPs.1
  · have hnMin_pos : (0 : ℝ) < (nMin : ℝ) := Nat.cast_pos.mpr hnMin
    have h1 : (nMin : ℝ) ≤ PB / P_max :=
      hnMin_le_div.trans (div_le_div_of_nonneg_right hPB_min hP_max.le)
    have h2 : P_max ≤ PB / (nMin : ℝ) := by
      rw [le_div_iff₀ hnMin_pos]
      have := (le_div_iff₀ hP_max).mp h1
      linarith
    exact hPs.2.trans h2

/-- **Main Evidence Preservation Theorem** (Paper Sect. 3, App. A.2 Eq. (A.5)):
The importance-weighted vernier integral over plateaus `nMin ≤ n ≤ nMax` and `(r, φ_c) ∈ [0, 1)²`
equals the exact native marginal integral over `P_s ∈ [P_lo, P_max]` and `τ ∈ [0, 1)`. -/
theorem vernier_evidence_eq_restricted
    (πP : ℝ → ℝ) (tRef : ℝ) {P_lo P_max PB_min PB PB_max : ℝ}
    (hP_lo : 0 < P_lo) (hP_lt : P_lo < P_max) (hPB_lo : P_max ≤ PB_min)
    (hPB_min : PB_min ≤ PB) (hPB_max : PB ≤ PB_max)
    {L : ℝ → ℝ → ℝ}
    (hInt : IntegrableOn (fun p : ℝ × ℝ => πP p.1 * L p.1 p.2)
      (Set.Icc P_lo P_max ×ˢ Set.Ico (0 : ℝ) 1)) :
    let nMin := Nat.floor (PB_min / P_max)
    let nMax := Nat.ceil (PB_max / P_lo)
    ∑ n ∈ Finset.Icc nMin nMax,
      orbitProposal nMin nMax n *
        ∫ r in Set.Ico (0 : ℝ) 1, ∫ φc in Set.Ico (0 : ℝ) 1,
          vernierWeight πP PB P_lo P_max nMin nMax n r *
            L (nativePeriod PB n r) (nativeTau tRef PB n r φc) =
      ∫ Ps in Set.Icc P_lo P_max, ∫ τ in Set.Ico (0 : ℝ) 1, πP Ps * L Ps τ := by
  intro nMin nMax
  have hPB_pos : 0 < PB := by linarith
  obtain ⟨hnMin, hnMin_le_nMax, hsub⟩ :=
    Icc_subset_plateau_union hP_lo hP_lt hPB_lo hPB_min hPB_max
  set f : ℝ → ℝ := fun Ps => ∫ τ in Set.Ico (0 : ℝ) 1, πP Ps * L Ps τ
  have hf_int : IntegrableOn f (Icc P_lo P_max) := by
    have hprod : Integrable (fun p : ℝ × ℝ => πP p.1 * L p.1 p.2)
        ((volume.restrict (Icc P_lo P_max)).prod (volume.restrict (Ico (0 : ℝ) 1))) := by
      rw [Measure.prod_restrict]
      exact hInt
    exact hprod.integral_prod_left
  have hterm : ∀ n ∈ Finset.Icc nMin nMax,
      orbitProposal nMin nMax n *
        ∫ r in Ico (0 : ℝ) 1, ∫ φc in Ico (0 : ℝ) 1,
          vernierWeight πP PB P_lo P_max nMin nMax n r *
            L (nativePeriod PB n r) (nativeTau tRef PB n r φc) =
      ∫ Ps in Ioc (PB / ((n : ℝ) + 1)) (PB / (n : ℝ)), (Icc P_lo P_max).indicator f Ps := by
    intro n hn
    obtain ⟨hlo, hhi⟩ := Finset.mem_Icc.mp hn
    have hn1 : 1 ≤ n := hnMin.trans hlo
    rw [← integral_const_mul]
    have hcongr : ∫ r in Ico (0 : ℝ) 1,
          orbitProposal nMin nMax n *
            ∫ φc in Ico (0 : ℝ) 1,
              vernierWeight πP PB P_lo P_max nMin nMax n r *
                L (nativePeriod PB n r) (nativeTau tRef PB n r φc) =
        ∫ r in Ico (0 : ℝ) 1,
          (PB / ((n : ℝ) + r) ^ 2) *
            (Icc P_lo P_max).indicator f (nativePeriod PB n r) := by
      refine setIntegral_congr_fun measurableSet_Ico fun r hr => ?_
      rw [integral_const_mul]
      have hshift :
          ∫ φc in Ico (0 : ℝ) 1, L (nativePeriod PB n r) (nativeTau tRef PB n r φc) =
            ∫ τ in Ico (0 : ℝ) 1, L (nativePeriod PB n r) τ := by
        unfold nativeTau
        exact integral_fract_shift (tRef * ((n : ℝ) + r) / PB) (L (nativePeriod PB n r))
      rw [hshift, ← mul_assoc,
        orbitProposal_mul_vernierWeight πP hPB_pos P_lo P_max hnMin hlo hhi hr.1 hr.2]
      by_cases hmem : nativePeriod PB n r ∈ Icc P_lo P_max
      · simp only [mem_Icc.mp hmem, and_self, ↓reduceIte, indicator_of_mem hmem]
        change πP (nativePeriod PB n r) * (PB / ((n : ℝ) + r) ^ 2) *
            ∫ τ in Ico (0 : ℝ) 1, L (nativePeriod PB n r) τ =
          (PB / ((n : ℝ) + r) ^ 2) *
            ∫ τ in Ico (0 : ℝ) 1, πP (nativePeriod PB n r) * L (nativePeriod PB n r) τ
        rw [integral_const_mul]
        ring
      · simp only [indicator_of_notMem hmem, mul_zero]
        split_ifs with hcond
        · exact absurd (mem_Icc.mpr hcond) hmem
        · simp
    rw [hcongr]
    exact setIntegral_nativePeriod_plateau hn1 hPB_pos ((Icc P_lo P_max).indicator f)
  rw [Finset.sum_congr rfl hterm]
  have hind_int : IntegrableOn ((Icc P_lo P_max).indicator f)
      (⋃ n ∈ Finset.Icc nMin nMax, Ioc (PB / ((n : ℝ) + 1)) (PB / (n : ℝ))) :=
    (hf_int.integrable_indicator measurableSet_Icc).integrableOn
  have hdisj := pairwiseDisjoint_plateaus hPB_pos (s := (Finset.Icc nMin nMax : Set ℕ))
    (fun n hn => hnMin.trans (Finset.mem_Icc.mp hn).1)
  rw [← integral_biUnion_finset (Finset.Icc nMin nMax) (fun _ _ => measurableSet_Ioc) hdisj
      (fun n hn => hind_int.mono_set (Set.subset_biUnion_of_mem
        (u := fun n : ℕ => Ioc (PB / ((n : ℝ) + 1)) (PB / (n : ℝ))) hn))]
  rw [biUnion_plateaus hPB_pos hnMin hnMin_le_nMax, setIntegral_indicator measurableSet_Icc,
    inter_eq_self_of_subset_right hsub]

/-- **Total Evidence Preservation with Excluded Region** (Paper Sect. 3, `sampling.py:1020-1060`):
Adding the analytic excluded-region contribution `F * L_planet` (where `F = ∫_{0}^{P_lo} π_P(P_s)`)
recovers the exact native evidence over `P_s ∈ (0, P_max]` and `τ ∈ [0, 1)`. -/
theorem vernier_evidence_add_excluded
    (πP : ℝ → ℝ) (tRef : ℝ) {P_lo P_max PB_min PB PB_max : ℝ}
    (hP_lo : 0 < P_lo) (hP_lt : P_lo < P_max) (hPB_lo : P_max ≤ PB_min)
    (hPB_min : PB_min ≤ PB) (hPB_max : PB ≤ PB_max)
    {L : ℝ → ℝ → ℝ} {L_planet : ℝ}
    (hL_excl : ∀ Ps ∈ Set.Ioo (0 : ℝ) P_lo, ∀ τ ∈ Set.Ico (0 : ℝ) 1, L Ps τ = L_planet)
    (hπ_int : IntegrableOn πP (Set.Ioc (0 : ℝ) P_max))
    (hInt : IntegrableOn (fun p : ℝ × ℝ => πP p.1 * L p.1 p.2)
      (Set.Icc P_lo P_max ×ˢ Set.Ico (0 : ℝ) 1)) :
    let nMin := Nat.floor (PB_min / P_max)
    let nMax := Nat.ceil (PB_max / P_lo)
    (∑ n ∈ Finset.Icc nMin nMax,
      orbitProposal nMin nMax n *
        ∫ r in Set.Ico (0 : ℝ) 1, ∫ φc in Set.Ico (0 : ℝ) 1,
          vernierWeight πP PB P_lo P_max nMin nMax n r *
            L (nativePeriod PB n r) (nativeTau tRef PB n r φc)) +
      (∫ Ps in Set.Ioo (0 : ℝ) P_lo, πP Ps) * L_planet =
      ∫ Ps in Set.Ioc (0 : ℝ) P_max, ∫ τ in Set.Ico (0 : ℝ) 1, πP Ps * L Ps τ := by
  intro nMin nMax
  rw [vernier_evidence_eq_restricted πP tRef hP_lo hP_lt hPB_lo hPB_min hPB_max hInt]
  set f : ℝ → ℝ := fun Ps => ∫ τ in Set.Ico (0 : ℝ) 1, πP Ps * L Ps τ
  have hf_hi_eq : ∫ Ps in Icc P_lo P_max, f Ps = ∫ Ps in Ioc P_lo P_max, f Ps :=
    integral_Icc_eq_integral_Ioc
  have hf_lo_eq : (∫ Ps in Ioo (0 : ℝ) P_lo, πP Ps) * L_planet =
      ∫ Ps in Ioc (0 : ℝ) P_lo, f Ps := by
    rw [← integral_Ioc_eq_integral_Ioo, ← integral_mul_const]
    rw [integral_Ioc_eq_integral_Ioo, integral_Ioc_eq_integral_Ioo]
    refine setIntegral_congr_fun measurableSet_Ioo fun Ps hPs => ?_
    have h1 : ∫ τ in Ico (0 : ℝ) 1, πP Ps * L Ps τ =
        ∫ τ in Ico (0 : ℝ) 1, πP Ps * L_planet :=
      setIntegral_congr_fun measurableSet_Ico fun τ hτ => by rw [hL_excl Ps hPs τ hτ]
    dsimp only [f]
    rw [h1, setIntegral_const, Real.volume_real_Ico_of_le zero_le_one]
    simp
  have hf_hi_int : IntegrableOn f (Ioc P_lo P_max) := by
    have hprod : Integrable (fun p : ℝ × ℝ => πP p.1 * L p.1 p.2)
        ((volume.restrict (Icc P_lo P_max)).prod (volume.restrict (Ico (0 : ℝ) 1))) := by
      rw [Measure.prod_restrict]
      exact hInt
    exact IntegrableOn.mono_set hprod.integral_prod_left Ioc_subset_Icc_self
  have hf_lo_int : IntegrableOn f (Ioc (0 : ℝ) P_lo) := by
    have hπ_lo : IntegrableOn (fun Ps => πP Ps * L_planet) (Ioc (0 : ℝ) P_lo) :=
      (hπ_int.mono_set (Ioc_subset_Ioc_right hP_lt.le)).mul_const L_planet
    refine hπ_lo.congr_fun_ae ?_
    rw [Filter.EventuallyEq, MeasureTheory.ae_restrict_congr_set Ioo_ae_eq_Ioc.symm]
    filter_upwards [ae_restrict_mem measurableSet_Ioo] with Ps hPs
    have h1 : ∫ τ in Ico (0 : ℝ) 1, πP Ps * L Ps τ =
        ∫ τ in Ico (0 : ℝ) 1, πP Ps * L_planet :=
      setIntegral_congr_fun measurableSet_Ico fun τ hτ => by rw [hL_excl Ps hPs τ hτ]
    dsimp only [f]
    rw [h1, setIntegral_const, Real.volume_real_Ico_of_le zero_le_one]
    simp
  rw [hf_hi_eq, hf_lo_eq, add_comm,
    ← setIntegral_union (Ioc_disjoint_Ioc_of_le le_rfl) measurableSet_Ioc hf_lo_int hf_hi_int,
    Ioc_union_Ioc_eq_Ioc hP_lo.le hP_lt.le]

/-- **Posterior Numerator Preservation via `withDensity`** (Paper Sect. 3):
For a nonnegative measurable period prior density `πP`, integrating any observable `g(P_s, τ)`
against the importance-weighted vernier mixture plus excluded-region contribution equals the exact
native posterior numerator with respect to the density measure `πP(P_s) dP_s`. -/
theorem vernier_posterior_withDensity_eq
    {πP : ℝ → ℝ} (hπ_meas : Measurable πP) (hπ_nn : ∀ Ps, 0 ≤ πP Ps)
    (tRef : ℝ) {P_lo P_max PB_min PB PB_max : ℝ}
    (hP_lo : 0 < P_lo) (hP_lt : P_lo < P_max) (hPB_lo : P_max ≤ PB_min)
    (hPB_min : PB_min ≤ PB) (hPB_max : PB ≤ PB_max)
    {L : ℝ → ℝ → ℝ} {L_planet : ℝ}
    (hL_excl : ∀ Ps ∈ Set.Ioo (0 : ℝ) P_lo, ∀ τ ∈ Set.Ico (0 : ℝ) 1, L Ps τ = L_planet)
    (g : ℝ → ℝ → ℝ)
    (hInt : IntegrableOn (fun p : ℝ × ℝ => πP p.1 * (L p.1 p.2 * g p.1 p.2))
      (Set.Icc P_lo P_max ×ˢ Set.Ico (0 : ℝ) 1))
    (hInt_excl : IntegrableOn (fun p : ℝ × ℝ => πP p.1 * g p.1 p.2)
      (Set.Ioo (0 : ℝ) P_lo ×ˢ Set.Ico (0 : ℝ) 1)) :
    let nMin := Nat.floor (PB_min / P_max)
    let nMax := Nat.ceil (PB_max / P_lo)
    let μ_prior : Measure ℝ :=
      (volume.restrict (Set.Ioc (0 : ℝ) P_max)).withDensity (fun Ps => ENNReal.ofReal (πP Ps))
    (∑ n ∈ Finset.Icc nMin nMax,
      orbitProposal nMin nMax n *
        ∫ r in Set.Ico (0 : ℝ) 1, ∫ φc in Set.Ico (0 : ℝ) 1,
          vernierWeight πP PB P_lo P_max nMin nMax n r *
            (L (nativePeriod PB n r) (nativeTau tRef PB n r φc) *
              g (nativePeriod PB n r) (nativeTau tRef PB n r φc))) +
      L_planet * ∫ Ps, (∫ τ in Set.Ico (0 : ℝ) 1, g Ps τ)
        ∂((volume.restrict (Set.Ioo (0 : ℝ) P_lo)).withDensity (fun Ps => ENNReal.ofReal (πP Ps))) =
      ∫ Ps, (∫ τ in Set.Ico (0 : ℝ) 1, L Ps τ * g Ps τ) ∂μ_prior := by
  intro nMin nMax μ_prior
  have hRHS :
      ∫ Ps, (∫ τ in Ico (0 : ℝ) 1, L Ps τ * g Ps τ) ∂μ_prior =
        ∫ Ps in Ioc (0 : ℝ) P_max, ∫ τ in Ico (0 : ℝ) 1, πP Ps * (L Ps τ * g Ps τ) := by
    rw [TauCeti.MeasureTheory.integral_withDensity_ofReal hπ_meas.aemeasurable
      (ae_of_all _ hπ_nn)]
    refine setIntegral_congr_fun measurableSet_Ioc fun Ps _ => ?_
    rw [smul_eq_mul, integral_const_mul]
  have hExcl :
      L_planet * ∫ Ps, (∫ τ in Ico (0 : ℝ) 1, g Ps τ)
        ∂((volume.restrict (Ioo (0 : ℝ) P_lo)).withDensity (fun Ps => ENNReal.ofReal (πP Ps))) =
        ∫ Ps in Ioc (0 : ℝ) P_lo, ∫ τ in Ico (0 : ℝ) 1, πP Ps * (L Ps τ * g Ps τ) := by
    rw [TauCeti.MeasureTheory.integral_withDensity_ofReal hπ_meas.aemeasurable
      (ae_of_all _ hπ_nn), ← integral_const_mul, ← integral_Ioc_eq_integral_Ioo]
    rw [integral_Ioc_eq_integral_Ioo, integral_Ioc_eq_integral_Ioo]
    refine setIntegral_congr_fun measurableSet_Ioo fun Ps hPs => ?_
    simp only [smul_eq_mul]
    rw [← mul_assoc, mul_comm L_planet (πP Ps), mul_assoc, ← integral_const_mul,
      ← integral_const_mul]
    refine setIntegral_congr_fun measurableSet_Ico fun τ hτ => ?_
    rw [hL_excl Ps hPs τ hτ]
  have hMain := vernier_evidence_eq_restricted πP tRef hP_lo hP_lt hPB_lo hPB_min hPB_max
    (L := fun Ps τ => L Ps τ * g Ps τ) hInt
  have hf_hi_int : IntegrableOn (fun Ps => ∫ τ in Ico (0 : ℝ) 1, πP Ps * (L Ps τ * g Ps τ))
      (Ioc P_lo P_max) := by
    have hprod : Integrable (fun p : ℝ × ℝ => πP p.1 * (L p.1 p.2 * g p.1 p.2))
        ((volume.restrict (Icc P_lo P_max)).prod (volume.restrict (Ico (0 : ℝ) 1))) := by
      rw [Measure.prod_restrict]
      exact hInt
    exact IntegrableOn.mono_set hprod.integral_prod_left Ioc_subset_Icc_self
  have hf_lo_int : IntegrableOn (fun Ps => ∫ τ in Ico (0 : ℝ) 1, πP Ps * (L Ps τ * g Ps τ))
      (Ioc (0 : ℝ) P_lo) := by
    have hprod : Integrable (fun p : ℝ × ℝ => πP p.1 * g p.1 p.2)
        ((volume.restrict (Ioo (0 : ℝ) P_lo)).prod (volume.restrict (Ico (0 : ℝ) 1))) := by
      rw [Measure.prod_restrict]
      exact hInt_excl
    have hg_lo : IntegrableOn (fun Ps => L_planet * ∫ τ in Ico (0 : ℝ) 1, πP Ps * g Ps τ)
        (Ioc (0 : ℝ) P_lo) := by
      have : IntegrableOn (fun Ps => ∫ τ in Ico (0 : ℝ) 1, πP Ps * g Ps τ) (Ioc (0 : ℝ) P_lo) := by
        rw [IntegrableOn, Measure.restrict_congr_set Ioo_ae_eq_Ioc.symm]
        exact hprod.integral_prod_left
      exact this.const_mul L_planet
    refine hg_lo.congr_fun_ae ?_
    rw [Filter.EventuallyEq, MeasureTheory.ae_restrict_congr_set Ioo_ae_eq_Ioc.symm]
    filter_upwards [ae_restrict_mem measurableSet_Ioo] with Ps hPs
    rw [← integral_const_mul]
    refine setIntegral_congr_fun measurableSet_Ico fun τ hτ => ?_
    rw [hL_excl Ps hPs τ hτ]
    ring
  rw [hMain, hExcl, hRHS, integral_Icc_eq_integral_Ioc, add_comm,
    ← setIntegral_union (Ioc_disjoint_Ioc_of_le le_rfl) measurableSet_Ioc hf_lo_int hf_hi_int,
    Ioc_union_Ioc_eq_Ioc hP_lo.le hP_lt.le]

/-- Uniform prior specialisation (`πP = 1 / P_max`, excluded mass `F = P_lo / P_max`). -/
theorem uniform_vernier_evidence_add_excluded
    (tRef : ℝ) {P_lo P_max PB_min PB PB_max : ℝ}
    (hP_lo : 0 < P_lo) (hP_lt : P_lo < P_max) (hPB_lo : P_max ≤ PB_min)
    (hPB_min : PB_min ≤ PB) (hPB_max : PB ≤ PB_max)
    {L : ℝ → ℝ → ℝ} {L_planet : ℝ}
    (hL_excl : ∀ Ps ∈ Set.Ioo (0 : ℝ) P_lo, ∀ τ ∈ Set.Ico (0 : ℝ) 1, L Ps τ = L_planet)
    (hInt : IntegrableOn (fun p : ℝ × ℝ => (1 / P_max) * L p.1 p.2)
      (Set.Icc P_lo P_max ×ˢ Set.Ico (0 : ℝ) 1)) :
    let nMin := Nat.floor (PB_min / P_max)
    let nMax := Nat.ceil (PB_max / P_lo)
    (∑ n ∈ Finset.Icc nMin nMax,
      orbitProposal nMin nMax n *
        ∫ r in Set.Ico (0 : ℝ) 1, ∫ φc in Set.Ico (0 : ℝ) 1,
          vernierWeight (fun _ => 1 / P_max) PB P_lo P_max nMin nMax n r *
            L (nativePeriod PB n r) (nativeTau tRef PB n r φc)) +
      (P_lo / P_max) * L_planet =
      ∫ Ps in Set.Ioc (0 : ℝ) P_max, ∫ τ in Set.Ico (0 : ℝ) 1, (1 / P_max) * L Ps τ := by
  intro nMin nMax
  have hF : ∫ _Ps in Set.Ioo (0 : ℝ) P_lo, (1 / P_max) = P_lo / P_max := by
    rw [setIntegral_const, Real.volume_real_Ioo_of_le hP_lo.le]
    simp [div_eq_mul_inv, mul_comm]
  rw [← hF]
  exact vernier_evidence_add_excluded (fun _ => 1 / P_max) tRef hP_lo hP_lt hPB_lo hPB_min hPB_max
    hL_excl (integrableOn_const (by simp)) hInt

/-- **Unweighted Period Density** (Paper App. A.4):
Without importance weights (`w ≡ 1`), a discrete orbit-count proposal `q` induces the period
density `q(n) * P_B / P_s^2` on each plateau `(P_B / (n + 1), P_B / n]`. -/
theorem unweighted_period_density (q : ℕ → ℝ) {n : ℕ} (hn : 1 ≤ n) {PB : ℝ} (hPB : 0 < PB)
    (h : ℝ → ℝ) :
    q n * ∫ r in Set.Ico (0 : ℝ) 1, h (nativePeriod PB n r) =
      ∫ Ps in Set.Ioc (PB / ((n : ℝ) + 1)) (PB / (n : ℝ)), (q n * PB / Ps ^ 2) * h Ps := by
  rw [← setIntegral_nativePeriod_plateau hn hPB (fun Ps => (q n * PB / Ps ^ 2) * h Ps),
    ← integral_const_mul]
  refine setIntegral_congr_fun measurableSet_Ico fun r hr => ?_
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hnr_ne : (n : ℝ) + r ≠ 0 := by linarith [hr.1]
  unfold nativePeriod
  field_simp [hPB.ne', hnr_ne]

end Pandora.Vernier
