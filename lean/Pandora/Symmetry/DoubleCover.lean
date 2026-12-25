import Mathlib.MeasureTheory.Integral.Prod
import Pandora.Defs
import TauCeti.MeasureTheory.Integral.Bochner.PeriodicStrip

/-!
# Double-Cover Symmetry and Edge-On Mirror Symmetry for Pandora 2

Formalises Appendix B.1–B.2 of `/astro/papers/pandora2/paper.tex` and the
corresponding code in `pandoramoon/` (`ellipse.py:25-26`, `ellipse.py:746-749`,
`ellipse.py:879-882`, `reparam.py:43-51`):

1. Circular node–phase symmetry (`circSkyVec_add_pi_add_pi`,
   `circSkyVec_phase_shift_half`, `circSkyVec_phase_shift_add_half`).
2. Eccentric node–argument symmetry (`orbitAxes_add_pi_add_pi`,
   `eccSkyVec_add_pi_add_pi`, `eccSkyVec_zero_eq_circSkyVec`) and the failure
   of the circular half-phase shift for `e > 0`
   (`eccSkyVec_half_phase_not_invariant`, reviewer bug #3).
3. Double-cover evidence and folded posterior expectation preservation
   (`doubleCover_integral_eq`, `doubleCover_fold_expectation_eq`), using
   `TauCeti.setIntegral_prod_Ico_sub_add_of_periodic` and
   `TauCeti.setIntegral_prod_Ico_sub_of_periodic`.
4. Edge-on circular mirror symmetry (`circSkyVec_edgeOn_eq`,
   `circSkyVec_edgeOn_fst`, `circSkyVec_edgeOn_neg`).
-/

open MeasureTheory Set

namespace Pandora.Symmetry

/-! ### 1. Circular node–phase symmetry (`e_s = 0`) -/

/-- Shifting both ascending-node longitude `Ω` and orbital phase angle `θ` by `π` leaves the
circular sky-plane vector invariant (App. B.1, `ellipse.py:25-26`). -/
theorem circSkyVec_add_pi_add_pi (Ω i θ : ℝ) :
    circSkyVec (Ω + Real.pi) i (θ + Real.pi) = circSkyVec Ω i θ := by
  simp [circSkyVec, Real.cos_add_pi, Real.sin_add_pi]

/-- Shifting `Ω ↦ Ω + π` and `θ ↦ θ - π` leaves `circSkyVec` invariant. -/
theorem circSkyVec_add_pi_sub_pi (Ω i θ : ℝ) :
    circSkyVec (Ω + Real.pi) i (θ - Real.pi) = circSkyVec Ω i θ := by
  simp [circSkyVec, Real.cos_add_pi, Real.sin_add_pi, Real.cos_sub_pi, Real.sin_sub_pi]

/-- Shifting `(Ω, τ) ↦ (Ω + π, τ - 1/2)` leaves the circular sky-plane vector unchanged. -/
theorem circSkyVec_phase_shift_half (Ω i t P τ : ℝ) :
    circSkyVec (Ω + Real.pi) i (2 * Real.pi * (t / P - (τ - 1 / 2))) =
      circSkyVec Ω i (2 * Real.pi * (t / P - τ)) := by
  have h : 2 * Real.pi * (t / P - (τ - 1 / 2)) = 2 * Real.pi * (t / P - τ) + Real.pi := by ring
  rw [h, circSkyVec_add_pi_add_pi]

/-- Shifting `(Ω, τ) ↦ (Ω + π, τ + 1/2)` leaves the circular sky-plane vector unchanged. -/
theorem circSkyVec_phase_shift_add_half (Ω i t P τ : ℝ) :
    circSkyVec (Ω + Real.pi) i (2 * Real.pi * (t / P - (τ + 1 / 2))) =
      circSkyVec Ω i (2 * Real.pi * (t / P - τ)) := by
  have h : 2 * Real.pi * (t / P - (τ + 1 / 2)) = 2 * Real.pi * (t / P - τ) - Real.pi := by ring
  rw [h, circSkyVec_add_pi_sub_pi]

/-! ### 2. Eccentric node–argument symmetry (`e_s > 0`) -/

/-- Shifting both ascending-node longitude `Ω` and argument of pericentre `ω` by `π` preserves
the eccentric orbital projection axes (App. B.1, `ellipse.py:746-749`). -/
theorem orbitAxes_add_pi_add_pi (Ω ω i : ℝ) :
    orbitAxes (Ω + Real.pi) (ω + Real.pi) i = orbitAxes Ω ω i := by
  simp [orbitAxes, Real.cos_add_pi, Real.sin_add_pi]

/-- Shifting `(Ω, ω) ↦ (Ω + π, ω + π)` preserves the eccentric sky-plane position vector
(App. B.1, `ellipse.py:879-882`). -/
theorem eccSkyVec_add_pi_add_pi (Ω ω i e E : ℝ) :
    eccSkyVec (Ω + Real.pi) (ω + Real.pi) i e E = eccSkyVec Ω ω i e E := by
  simp [eccSkyVec, orbitAxes_add_pi_add_pi]

/-- When `e = 0` and `ω = 0`, the eccentric sky-plane vector reduces to `circSkyVec`. -/
theorem eccSkyVec_zero_eq_circSkyVec (Ω i E : ℝ) :
    eccSkyVec Ω 0 i 0 E = circSkyVec Ω i E := by
  ext <;> simp [eccSkyVec, orbitAxes, circSkyVec] <;> ring

/-- For any positive eccentricity `e > 0`, the circular half-phase shift
`(Ω, E) ↦ (Ω + π, E + π)` does not preserve `eccSkyVec` (App. B.1, reviewer bug #3). -/
theorem eccSkyVec_half_phase_not_invariant {e : ℝ} (he : 0 < e) :
    eccSkyVec (0 + Real.pi) 0 0 e (0 + Real.pi) ≠ eccSkyVec 0 0 0 e 0 := by
  intro h
  have h1 := congrArg Prod.fst h
  simp [eccSkyVec, orbitAxes, Real.cos_pi, Real.sin_pi] at h1
  linarith

/-! ### 3. Double-cover evidence & folded posterior preservation -/

/-- Canonical folding map for ascending-node longitude `Ω` onto `[0, π)` (`reparam.py:43-51`). -/
noncomputable def foldOmega (Ω : ℝ) : ℝ :=
  if Ω < Real.pi then Ω else Ω - Real.pi

/-- Canonical folding map for orbital phase `τ` accompanying `foldOmega` onto `[0, 1)`
(`reparam.py:43-51`). -/
noncomputable def foldTau (Ω τ : ℝ) : ℝ :=
  if Ω < Real.pi then τ else Int.fract (τ - 1 / 2)

private lemma fract_sub_half_eq_fract_add_half (τ : ℝ) :
    Int.fract (τ - 1 / 2) = Int.fract (τ + 1 / 2) := by
  have h : τ + 1 / 2 = (τ - 1 / 2) + 1 := by ring
  rw [h, Int.fract_add_one]

private lemma fract_add_half_eq_of_lt_half {τ : ℝ} (h0 : 0 ≤ τ) (h1 : τ < 1 / 2) :
    Int.fract (τ + 1 / 2) = τ + 1 / 2 :=
  Int.fract_eq_self.2 ⟨by linarith, by linarith⟩

private lemma fract_add_half_eq_of_ge_half {τ : ℝ} (h0 : 1 / 2 ≤ τ) (h1 : τ < 1) :
    Int.fract (τ + 1 / 2) = τ - 1 / 2 := by
  have h : τ + 1 / 2 = (τ - 1 / 2) + 1 := by ring
  rw [h, Int.fract_add_one, Int.fract_eq_self.2 ⟨by linarith, by linarith⟩]

private lemma integrableOn_prod_Ico_shift {F : ℝ → ℝ → ℝ}
    (hshift : ∀ Ω ∈ Ico 0 Real.pi, ∀ τ ∈ Ico (0 : ℝ) 1,
      F (Ω + Real.pi) (Int.fract (τ + 1 / 2)) = F Ω τ)
    (hInt : IntegrableOn (fun p : ℝ × ℝ => F p.1 p.2) (Ico 0 Real.pi ×ˢ Ico (0 : ℝ) 1)) :
    IntegrableOn (fun p : ℝ × ℝ => F p.1 p.2)
      (Ico Real.pi (2 * Real.pi) ×ˢ Ico (0 : ℝ) 1) := by
  have hsplit : Ico (0 : ℝ) 1 = Ico (0 : ℝ) (1 / 2) ∪ Ico (1 / 2) 1 :=
    (Ico_union_Ico_eq_Ico (by norm_num) (by norm_num)).symm
  rw [hsplit, prod_union]
  refine IntegrableOn.union ?_ ?_
  · let T : ℝ × ℝ → ℝ × ℝ := Prod.map (· + (-Real.pi)) (· + (1 / 2))
    have hm : MeasurePreserving T (volume.prod volume) (volume.prod volume) :=
      (measurePreserving_add_right volume (-Real.pi)).prod
        (measurePreserving_add_right volume (1 / 2))
    have he : MeasurableEmbedding T :=
      (measurableEmbedding_addRight (-Real.pi)).prodMap (measurableEmbedding_addRight (1 / 2))
    have hsub : T ⁻¹' (Ico 0 Real.pi ×ˢ Ico (1 / 2) 1) =
        Ico Real.pi (2 * Real.pi) ×ˢ Ico 0 (1 / 2) := by
      ext ⟨Ω, τ⟩
      simp only [T, mem_preimage, Prod.map_apply, mem_prod, mem_Ico]
      constructor <;> intro ⟨⟨h1, h2⟩, ⟨h3, h4⟩⟩ <;>
        exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩
    have hcomp : IntegrableOn ((fun p : ℝ × ℝ => F p.1 p.2) ∘ T)
        (Ico Real.pi (2 * Real.pi) ×ˢ Ico 0 (1 / 2)) := by
      rw [← hsub]
      exact (hm.integrableOn_comp_preimage he).2
        (hInt.mono_set (prod_mono Subset.rfl (Ico_subset_Ico_left (by norm_num))))
    refine hcomp.congr_fun (fun ⟨Ω, τ⟩ ⟨hΩ, hτ⟩ => ?_) (measurableSet_Ico.prod measurableSet_Ico)
    simp only [Function.comp_apply, T, Prod.map_apply]
    have hΩ' : Ω + (-Real.pi) ∈ Ico 0 Real.pi := ⟨by linarith [hΩ.1], by linarith [hΩ.2]⟩
    have hτ' : τ + (1 / 2) ∈ Ico (0 : ℝ) 1 := ⟨by linarith [hτ.1], by linarith [hτ.2]⟩
    have h := hshift (Ω + (-Real.pi)) hΩ' (τ + 1 / 2) hτ'
    have hf : Int.fract (τ + 1 / 2 + 1 / 2) = τ := by
      have : τ + 1 / 2 + 1 / 2 = τ + 1 := by ring
      rw [this, Int.fract_add_one, Int.fract_eq_self.2 ⟨hτ.1, by linarith [hτ.2]⟩]
    rw [hf, show Ω + (-Real.pi) + Real.pi = Ω by ring] at h
    exact h.symm
  · let T : ℝ × ℝ → ℝ × ℝ := Prod.map (· + (-Real.pi)) (· + (-1 / 2))
    have hm : MeasurePreserving T (volume.prod volume) (volume.prod volume) :=
      (measurePreserving_add_right volume (-Real.pi)).prod
        (measurePreserving_add_right volume (-1 / 2))
    have he : MeasurableEmbedding T :=
      (measurableEmbedding_addRight (-Real.pi)).prodMap (measurableEmbedding_addRight (-1 / 2))
    have hsub : T ⁻¹' (Ico 0 Real.pi ×ˢ Ico 0 (1 / 2)) =
        Ico Real.pi (2 * Real.pi) ×ˢ Ico (1 / 2) 1 := by
      ext ⟨Ω, τ⟩
      simp only [T, mem_preimage, Prod.map_apply, mem_prod, mem_Ico]
      constructor <;> intro ⟨⟨h1, h2⟩, ⟨h3, h4⟩⟩ <;>
        exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩
    have hcomp : IntegrableOn ((fun p : ℝ × ℝ => F p.1 p.2) ∘ T)
        (Ico Real.pi (2 * Real.pi) ×ˢ Ico (1 / 2) 1) := by
      rw [← hsub]
      exact (hm.integrableOn_comp_preimage he).2
        (hInt.mono_set (prod_mono Subset.rfl (Ico_subset_Ico_right (by norm_num))))
    refine hcomp.congr_fun (fun ⟨Ω, τ⟩ ⟨hΩ, hτ⟩ => ?_) (measurableSet_Ico.prod measurableSet_Ico)
    simp only [Function.comp_apply, T, Prod.map_apply]
    have hΩ' : Ω + (-Real.pi) ∈ Ico 0 Real.pi := ⟨by linarith [hΩ.1], by linarith [hΩ.2]⟩
    have hτ' : τ + (-1 / 2) ∈ Ico (0 : ℝ) 1 := ⟨by linarith [hτ.1], by linarith [hτ.2]⟩
    have h := hshift (Ω + (-Real.pi)) hΩ' (τ + (-1 / 2)) hτ'
    have hf : Int.fract (τ + (-1 / 2) + 1 / 2) = τ := by
      have : τ + (-1 / 2) + 1 / 2 = τ := by ring
      rw [this, Int.fract_eq_self.2 ⟨by linarith [hτ.1], hτ.2⟩]
    rw [hf, show Ω + (-Real.pi) + Real.pi = Ω by ring] at h
    exact h.symm

private lemma setIntegral_tau_shift_eq {F : ℝ → ℝ → ℝ} {Ω : ℝ}
    (hshift : ∀ τ ∈ Ico (0 : ℝ) 1, F (Ω + Real.pi) (Int.fract (τ + 1 / 2)) = F Ω τ)
    (hInt1 : IntegrableOn (F Ω) (Ico (0 : ℝ) 1))
    (hInt2 : IntegrableOn (F (Ω + Real.pi)) (Ico (0 : ℝ) 1)) :
    ∫ τ in Ico (0 : ℝ) 1, F (Ω + Real.pi) τ = ∫ τ in Ico (0 : ℝ) 1, F Ω τ := by
  have hsplit : Ico (0 : ℝ) 1 = Ico (0 : ℝ) (1 / 2) ∪ Ico (1 / 2) 1 :=
    (Ico_union_Ico_eq_Ico (by norm_num) (by norm_num)).symm
  have hdisj : Disjoint (Ico (0 : ℝ) (1 / 2)) (Ico (1 / 2) 1) := Ico_disjoint_Ico_same
  have hL : ∫ τ in Ico (0 : ℝ) (1 / 2), F Ω τ =
      ∫ τ in Ico (1 / 2) 1, F (Ω + Real.pi) τ := by
    calc ∫ τ in Ico (0 : ℝ) (1 / 2), F Ω τ
        = ∫ τ in Ico (0 : ℝ) (1 / 2), F (Ω + Real.pi) (τ + 1 / 2) := by
          refine setIntegral_congr_fun measurableSet_Ico fun τ hτ => ?_
          rw [← hshift τ ⟨hτ.1, by linarith [hτ.2]⟩, fract_add_half_eq_of_lt_half hτ.1 hτ.2]
      _ = ∫ τ in Ico (1 / 2) 1, F (Ω + Real.pi) τ := by
          have hm := measurePreserving_add_right (volume : Measure ℝ) (1 / 2)
          have he := measurableEmbedding_addRight (1 / 2 : ℝ)
          have hpre : (· + (1 / 2 : ℝ)) ⁻¹' Ico (1 / 2) 1 = Ico (0 : ℝ) (1 / 2) := by
            ext τ; simp only [mem_preimage, mem_Ico]
            constructor <;> intro ⟨h1, h2⟩ <;> exact ⟨by linarith, by linarith⟩
          rw [← hpre]
          exact hm.setIntegral_preimage_emb he (F (Ω + Real.pi)) (Ico (1 / 2) 1)
  have hR : ∫ τ in Ico (1 / 2) 1, F Ω τ =
      ∫ τ in Ico (0 : ℝ) (1 / 2), F (Ω + Real.pi) τ := by
    calc ∫ τ in Ico (1 / 2) 1, F Ω τ
        = ∫ τ in Ico (1 / 2) 1, F (Ω + Real.pi) (τ - 1 / 2) := by
          refine setIntegral_congr_fun measurableSet_Ico fun τ hτ => ?_
          rw [← hshift τ ⟨by linarith [hτ.1], hτ.2⟩, fract_add_half_eq_of_ge_half hτ.1 hτ.2]
      _ = ∫ τ in Ico (0 : ℝ) (1 / 2), F (Ω + Real.pi) τ := by
          have hm := measurePreserving_add_right (volume : Measure ℝ) (-1 / 2)
          have he := measurableEmbedding_addRight (-1 / 2 : ℝ)
          have hpre : (· + (-1 / 2 : ℝ)) ⁻¹' Ico (0 : ℝ) (1 / 2) = Ico (1 / 2) 1 := by
            ext τ; simp only [mem_preimage, mem_Ico]
            constructor <;> intro ⟨h1, h2⟩ <;> exact ⟨by linarith, by linarith⟩
          have heq : (fun τ => F (Ω + Real.pi) (τ - 1 / 2)) =
              (fun τ => F (Ω + Real.pi) (τ + (-1 / 2))) := by
            ext τ; congr 1; ring
          rw [heq, ← hpre]
          exact hm.setIntegral_preimage_emb he (F (Ω + Real.pi)) (Ico (0 : ℝ) (1 / 2))
  rw [hsplit,
    setIntegral_union hdisj measurableSet_Ico
      (hInt2.mono_set (Ico_subset_Ico_right (by norm_num)))
      (hInt2.mono_set (Ico_subset_Ico_left (by norm_num))),
    setIntegral_union hdisj measurableSet_Ico
      (hInt1.mono_set (Ico_subset_Ico_right (by norm_num)))
      (hInt1.mono_set (Ico_subset_Ico_left (by norm_num))),
    hL, hR, add_comm]

private theorem doubleCover_integral_eq_of_shift {F : ℝ → ℝ → ℝ}
    (hshift : ∀ Ω ∈ Ico 0 Real.pi, ∀ τ ∈ Ico (0 : ℝ) 1,
      F (Ω + Real.pi) (Int.fract (τ + 1 / 2)) = F Ω τ)
    (hInt : IntegrableOn (fun p : ℝ × ℝ => F p.1 p.2) (Ico 0 Real.pi ×ˢ Ico (0 : ℝ) 1)) :
    (1 / (2 * Real.pi)) * ∫ Ω in Ico 0 (2 * Real.pi), ∫ τ in Ico (0 : ℝ) 1, F Ω τ
      = (1 / Real.pi) * ∫ Ω in Ico 0 Real.pi, ∫ τ in Ico (0 : ℝ) 1, F Ω τ := by
  let G : ℝ → ℝ := fun Ω => ∫ τ in Ico (0 : ℝ) 1, F Ω τ
  let Gper : ℝ → ℝ := fun Ω => G (toIcoMod Real.pi_pos 0 Ω)
  let f : Unit × ℝ → ℝ := fun p => Gper p.2
  have hf_per : ∀ x t, f (x, t + Real.pi) = f (x, t) := fun _ t => by
    simp only [f, Gper, toIcoMod_add_right]
  have hGper_eq_Ico : EqOn Gper G (Ico 0 Real.pi) := fun Ω hΩ => by
    simp only [Gper, (toIcoMod_eq_self Real.pi_pos (a := 0) (b := Ω)).2 (by simpa using hΩ)]
  have hInt_right : IntegrableOn (fun p : ℝ × ℝ => F p.1 p.2)
      (Ico Real.pi (2 * Real.pi) ×ˢ Ico (0 : ℝ) 1) :=
    integrableOn_prod_Ico_shift hshift hInt
  have hae_left : ∀ᵐ Ω ∂volume.restrict (Ico 0 Real.pi),
      IntegrableOn (F Ω) (Ico (0 : ℝ) 1) := by
    have h := hInt
    rw [IntegrableOn, Measure.volume_eq_prod, ← Measure.prod_restrict] at h
    exact h.prod_right_ae
  have hae_right : ∀ᵐ Ω ∂volume.restrict (Ico Real.pi (2 * Real.pi)),
      IntegrableOn (F Ω) (Ico (0 : ℝ) 1) := by
    have h := hInt_right
    rw [IntegrableOn, Measure.volume_eq_prod, ← Measure.prod_restrict] at h
    exact h.prod_right_ae
  have hae_right_shift : ∀ᵐ Ω ∂volume.restrict (Ico 0 Real.pi),
      IntegrableOn (F (Ω + Real.pi)) (Ico (0 : ℝ) 1) := by
    have hm := measurePreserving_add_right (volume : Measure ℝ) Real.pi
    have he := measurableEmbedding_addRight Real.pi
    have hpre : (· + Real.pi) ⁻¹' Ico Real.pi (2 * Real.pi) = Ico 0 Real.pi := by
      ext Ω; simp only [mem_preimage, mem_Ico]
      constructor <;> intro ⟨h1, h2⟩ <;> exact ⟨by linarith, by linarith⟩
    have hm_res : MeasurePreserving (· + Real.pi) (volume.restrict (Ico 0 Real.pi))
        (volume.restrict (Ico Real.pi (2 * Real.pi))) := by
      rw [← hpre]
      exact hm.restrict_preimage_emb he (Ico Real.pi (2 * Real.pi))
    exact hm_res.quasiMeasurePreserving.ae hae_right
  have hae_G_eq : ∀ᵐ Ω ∂volume.restrict (Ico 0 Real.pi), G (Ω + Real.pi) = G Ω := by
    filter_upwards [ae_restrict_mem measurableSet_Ico, hae_left, hae_right_shift]
      with Ω hΩ h1 h2
    exact setIntegral_tau_shift_eq (hshift Ω hΩ) h1 h2
  have hae_Gper_right : Gper =ᵐ[volume.restrict (Ico Real.pi (2 * Real.pi))] G := by
    have hm := measurePreserving_add_right (volume : Measure ℝ) (-Real.pi)
    have he := measurableEmbedding_addRight (-Real.pi)
    have hpre : (· + (-Real.pi)) ⁻¹' Ico 0 Real.pi = Ico Real.pi (2 * Real.pi) := by
      ext Ω; simp only [mem_preimage, mem_Ico]
      constructor <;> intro ⟨h1, h2⟩ <;> exact ⟨by linarith, by linarith⟩
    have hm_res : MeasurePreserving (· + (-Real.pi)) (volume.restrict (Ico Real.pi (2 * Real.pi)))
        (volume.restrict (Ico 0 Real.pi)) := by
      rw [← hpre]
      exact hm.restrict_preimage_emb he (Ico 0 Real.pi)
    filter_upwards [ae_restrict_mem measurableSet_Ico,
      hm_res.quasiMeasurePreserving.ae hae_G_eq] with Ω hΩ hEq
    have hΩ' : Ω + (-Real.pi) ∈ Ico 0 Real.pi := ⟨by linarith [hΩ.1], by linarith [hΩ.2]⟩
    have h1 : Gper Ω = Gper (Ω + (-Real.pi)) := by
      simp only [Gper]
      have hΩ_eq : Ω = (Ω + (-Real.pi)) + Real.pi := by ring
      conv_lhs => rw [hΩ_eq, toIcoMod_add_right]
    rw [h1, hGper_eq_Ico hΩ']
    simpa [show Ω + (-Real.pi) + Real.pi = Ω by ring] using hEq.symm
  have hae_Gper_all : Gper =ᵐ[volume.restrict (Ico 0 (2 * Real.pi))] G := by
    have hsplit : Ico (0 : ℝ) (2 * Real.pi) = Ico 0 Real.pi ∪ Ico Real.pi (2 * Real.pi) :=
      (Ico_union_Ico_eq_Ico Real.pi_pos.le (by linarith [Real.pi_pos])).symm
    change ∀ᵐ Ω ∂volume.restrict (Ico 0 (2 * Real.pi)), Gper Ω = G Ω
    rw [hsplit, ae_restrict_union_iff]
    refine ⟨?_, hae_Gper_right⟩
    filter_upwards [ae_restrict_mem measurableSet_Ico] with Ω hΩ
    exact hGper_eq_Ico hΩ
  have hG_int_left : IntegrableOn G (Ico 0 Real.pi) := by
    have h := hInt
    rw [IntegrableOn, Measure.volume_eq_prod, ← Measure.prod_restrict] at h
    exact (h.integral_prod_left : _)
  have hGper_int_left : IntegrableOn Gper (Ico 0 Real.pi) :=
    hG_int_left.congr_fun (fun Ω hΩ => (hGper_eq_Ico hΩ).symm) measurableSet_Ico
  have hGper_int_right : IntegrableOn Gper (Ico Real.pi (2 * Real.pi)) := by
    have hm := measurePreserving_add_right (volume : Measure ℝ) (-Real.pi)
    have he := measurableEmbedding_addRight (-Real.pi)
    have hpre : (· + (-Real.pi)) ⁻¹' Ico 0 Real.pi = Ico Real.pi (2 * Real.pi) := by
      ext Ω; simp only [mem_preimage, mem_Ico]
      constructor <;> intro ⟨h1, h2⟩ <;> exact ⟨by linarith, by linarith⟩
    have hcomp := (hm.integrableOn_comp_preimage he).2 hGper_int_left
    rw [hpre] at hcomp
    refine hcomp.congr_fun (fun Ω _ => ?_) measurableSet_Ico
    simp only [Function.comp_apply, Gper]
    have : Ω = (Ω + (-Real.pi)) + Real.pi := by ring
    conv_rhs => rw [this, toIcoMod_add_right]
  let μ : Measure Unit := Measure.dirac ()
  have hf_int_right : IntegrableOn f (univ ×ˢ Ico Real.pi (Real.pi + Real.pi)) (μ.prod volume) := by
    rw [show Real.pi + Real.pi = 2 * Real.pi by ring, IntegrableOn,
      ← Measure.prod_restrict, Measure.restrict_univ]
    exact hGper_int_right.comp_snd μ
  have hdouble := TauCeti.setIntegral_prod_Ico_sub_add_of_periodic (μ := μ)
    (s := univ) (a := Real.pi) (c := Real.pi) MeasurableSet.univ hf_per hf_int_right
  have hshift_int := TauCeti.setIntegral_prod_Ico_sub_of_periodic (μ := μ)
    (s := univ) (a := Real.pi) (c := Real.pi) hf_per
  have hGper_two : ∫ Ω in Ico 0 (2 * Real.pi), Gper Ω = 2 * ∫ Ω in Ico 0 Real.pi, Gper Ω := by
    rw [← hshift_int] at hdouble
    simp only [sub_self, show Real.pi + Real.pi = 2 * Real.pi by ring, two_nsmul] at hdouble
    have hI : IntegrableOn Gper (Ico 0 (2 * Real.pi)) := by
      rw [show Ico 0 (2 * Real.pi) = Ico 0 Real.pi ∪ Ico Real.pi (2 * Real.pi) from
        (Ico_union_Ico_eq_Ico Real.pi_pos.le (by linarith [Real.pi_pos])).symm]
      exact hGper_int_left.union hGper_int_right
    have hLHS : ∫ z in univ ×ˢ Ico 0 (2 * Real.pi), f z ∂μ.prod volume =
        ∫ Ω in Ico 0 (2 * Real.pi), Gper Ω := by
      rw [← Measure.prod_restrict, Measure.restrict_univ, integral_prod _ (hI.comp_snd μ)]
      simp [μ]
    have hRHS : ∫ z in univ ×ˢ Ico 0 Real.pi, f z ∂μ.prod volume =
        ∫ Ω in Ico 0 Real.pi, Gper Ω := by
      rw [← Measure.prod_restrict, Measure.restrict_univ,
        integral_prod _ (hGper_int_left.comp_snd μ)]
      simp [μ]
    rw [hLHS, hRHS] at hdouble
    linarith
  have hI_eq : ∫ Ω in Ico 0 (2 * Real.pi), G Ω = 2 * ∫ Ω in Ico 0 Real.pi, G Ω := by
    calc ∫ Ω in Ico 0 (2 * Real.pi), G Ω
        = ∫ Ω in Ico 0 (2 * Real.pi), Gper Ω := integral_congr_ae hae_Gper_all.symm
      _ = 2 * ∫ Ω in Ico 0 Real.pi, Gper Ω := hGper_two
      _ = 2 * ∫ Ω in Ico 0 Real.pi, G Ω := by
          congr 1
          exact setIntegral_congr_fun measurableSet_Ico fun Ω hΩ => hGper_eq_Ico hΩ
  change (1 / (2 * Real.pi)) * ∫ Ω in Ico 0 (2 * Real.pi), G Ω =
    (1 / Real.pi) * ∫ Ω in Ico 0 Real.pi, G Ω
  rw [hI_eq]
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  field_simp

/-- Double-cover evidence preservation: for any function `F(Ω, τ)` invariant under the
half-period shift `(Ω, τ) ↦ (Ω + π, fract(τ + 1/2))` and integrable on `[0, π) × [0, 1)`,
the normalised integral over `[0, 2π) × [0, 1)` equals that over `[0, π) × [0, 1)`
(App. B.1, Eq. (B.1)). -/
theorem doubleCover_integral_eq {F : ℝ → ℝ → ℝ}
    (hper : ∀ Ω τ, F (Ω + Real.pi) (Int.fract (τ + 1 / 2)) = F Ω τ)
    (hInt : IntegrableOn (fun p : ℝ × ℝ => F p.1 p.2) (Ico 0 Real.pi ×ˢ Ico (0 : ℝ) 1)) :
    (1 / (2 * Real.pi)) * ∫ Ω in Ico 0 (2 * Real.pi), ∫ τ in Ico (0 : ℝ) 1, F Ω τ
      = (1 / Real.pi) * ∫ Ω in Ico 0 Real.pi, ∫ τ in Ico (0 : ℝ) 1, F Ω τ :=
  doubleCover_integral_eq_of_shift (fun Ω _ τ _ => hper Ω τ) hInt

/-- Folded posterior expectation preservation: for any observable `g` on the canonical domain
`[0, π) × [0, 1)` and any weight `L` invariant under `(Ω, τ) ↦ (Ω + π, fract(τ - 1/2))`,
the expectation of `g ∘ (foldOmega, foldTau)` over `[0, 2π) × [0, 1)` equals the expectation
of `g` over `[0, π) × [0, 1)` (App. B.1, `reparam.py:43-51`). -/
theorem doubleCover_fold_expectation_eq {L g : ℝ → ℝ → ℝ}
    (hL : ∀ Ω τ, L (Ω + Real.pi) (Int.fract (τ - 1 / 2)) = L Ω τ)
    (hInt : IntegrableOn (fun p : ℝ × ℝ => L p.1 p.2 * g p.1 p.2)
      (Ico 0 Real.pi ×ˢ Ico (0 : ℝ) 1)) :
    (1 / (2 * Real.pi)) * ∫ Ω in Ico 0 (2 * Real.pi), ∫ τ in Ico (0 : ℝ) 1,
        L Ω τ * g (foldOmega Ω) (foldTau Ω τ)
      = (1 / Real.pi) * ∫ Ω in Ico 0 Real.pi, ∫ τ in Ico (0 : ℝ) 1, L Ω τ * g Ω τ := by
  let F : ℝ → ℝ → ℝ := fun Ω τ => L Ω τ * g (foldOmega Ω) (foldTau Ω τ)
  have hshift : ∀ Ω ∈ Ico 0 Real.pi, ∀ τ ∈ Ico (0 : ℝ) 1,
      F (Ω + Real.pi) (Int.fract (τ + 1 / 2)) = F Ω τ := by
    intro Ω hΩ τ hτ
    have hΩ1 : Ω < Real.pi := hΩ.2
    have hΩ2 : ¬(Ω + Real.pi < Real.pi) := by linarith [hΩ.1]
    have hτ_fold : Int.fract (Int.fract (τ - 1 / 2) - 1 / 2) = τ := by
      have h : Int.fract (τ - 1 / 2) - 1 / 2 = τ - 1 - (⌊τ - 1 / 2⌋ : ℝ) := by
        rw [Int.fract]; ring
      rw [h, Int.fract_sub_intCast, show τ - 1 = τ + (-1 : ℤ) by push_cast; ring,
        Int.fract_add_intCast, Int.fract_eq_self.2 ⟨hτ.1, hτ.2⟩]
    simp only [F, foldOmega, foldTau, ite_eq_left hΩ1, ite_eq_right hΩ2,
      ← fract_sub_half_eq_fract_add_half, hL Ω τ, hτ_fold, add_sub_cancel_right]
  have hF_eq : ∀ Ω ∈ Ico 0 Real.pi, ∀ τ ∈ Ico (0 : ℝ) 1, F Ω τ = L Ω τ * g Ω τ := by
    intro Ω hΩ τ _
    simp [F, foldOmega, foldTau, hΩ.2]
  have hIntF : IntegrableOn (fun p : ℝ × ℝ => F p.1 p.2) (Ico 0 Real.pi ×ˢ Ico (0 : ℝ) 1) :=
    hInt.congr_fun (fun p hp => (hF_eq p.1 hp.1 p.2 hp.2).symm)
      (measurableSet_Ico.prod measurableSet_Ico)
  have hmain := doubleCover_integral_eq_of_shift hshift hIntF
  rw [hmain]
  congr 1
  refine setIntegral_congr_fun measurableSet_Ico fun Ω hΩ => ?_
  exact setIntegral_congr_fun measurableSet_Ico fun τ hτ => hF_eq Ω hΩ τ hτ

/-! ### 4. Edge-on circular mirror symmetry -/

/-- Explicit form of the circular sky-plane vector at edge-on inclination `i = π/2`. -/
theorem circSkyVec_edgeOn_eq (Ω θ : ℝ) :
    circSkyVec Ω (Real.pi / 2) θ = (Real.cos Ω * Real.cos θ, Real.sin Ω * Real.cos θ) := by
  simp [circSkyVec, Real.cos_pi_div_two]

/-- The first component of an edge-on circular sky-plane vector is `cos Ω * cos θ`. -/
theorem circSkyVec_edgeOn_fst (Ω θ : ℝ) :
    (circSkyVec Ω (Real.pi / 2) θ).1 = Real.cos Ω * Real.cos θ := by
  simp [circSkyVec_edgeOn_eq]

/-- Sky-projection mirror symmetry for edge-on circular orbits (`i = π/2`): negating the
orbital phase angle `θ` leaves `circSkyVec` unchanged (App. B.2). -/
theorem circSkyVec_edgeOn_neg (Ω θ : ℝ) :
    circSkyVec Ω (Real.pi / 2) (-θ) = circSkyVec Ω (Real.pi / 2) θ := by
  simp [circSkyVec_edgeOn_eq, Real.cos_neg]

end Pandora.Symmetry
