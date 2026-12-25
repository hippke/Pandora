import Pandora.Defs
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Data.Finset.Interval
import Mathlib.Data.Set.Pairwise.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Vernier Coordinate Bijection, Stroboscopic Phase, and Orbit-Count Proposal

Formalises:
1. The forward-inverse bijection between native `(P_s, τ)` and vernier `(φ_c, r, n)` coordinates
   (Eqs. (3)–(4), `reparam.py:87-123`).
2. Stroboscopic mid-transit phase invariance across transit epochs (Eq. (5)).
3. Positivity, normalisation, closed-form CDF, strict monotonicity, and `[0, 1)` interval partition
   for the discrete marginal proposal `orbitProposal` (Eq. (15), `reparam.py:63-64`).
-/

namespace Pandora.Vernier

private lemma fract_sub_fract (a b : ℝ) :
    Int.fract (a - Int.fract b) = Int.fract (a - b) := by
  have h : a - Int.fract b = a - b + (⌊b⌋ : ℤ) := by
    simp only [Int.fract]
    ring
  rw [h, Int.fract_add_intCast]

private lemma vernierN_add_vernierR {PB Ps : ℝ} (hPB : 0 < PB) (hPs : 0 < Ps) :
    (vernierN PB Ps : ℝ) + vernierR PB Ps = PB / Ps := by
  have hnonneg : 0 ≤ PB / Ps := div_nonneg hPB.le hPs.le
  simp only [vernierN, vernierR, Int.fract]
  have hfloor : (Nat.floor (PB / Ps) : ℝ) = (⌊PB / Ps⌋ : ℝ) := by
    exact_mod_cast Int.natCast_floor_eq_floor hnonneg
  rw [hfloor]
  ring

/-! ### Forward-inverse bijection -/

/-- The inverse period map recovers `P_s` from `(vernierN PB Ps, vernierR PB Ps)`. -/
theorem nativePeriod_vernier {PB Ps : ℝ} (hPB : 0 < PB) (hPs : 0 < Ps) :
    nativePeriod PB (vernierN PB Ps) (vernierR PB Ps) = Ps := by
  simp only [nativePeriod, vernierN_add_vernierR hPB hPs]
  have hPB0 : PB ≠ 0 := hPB.ne'
  have hPs0 : Ps ≠ 0 := hPs.ne'
  field_simp

/-- The inverse phase map recovers `τ ∈ [0, 1)` from the vernier coordinates. -/
theorem nativeTau_vernier {tRef PB Ps τ : ℝ}
    (hPB : 0 < PB) (hPs : 0 < Ps) (hτ0 : 0 ≤ τ) (hτ1 : τ < 1) :
    nativeTau tRef PB (vernierN PB Ps) (vernierR PB Ps) (vernierPhi tRef Ps τ) = τ := by
  simp only [nativeTau, vernierPhi, vernierN_add_vernierR hPB hPs]
  have hPB0 : PB ≠ 0 := hPB.ne'
  have hPs0 : Ps ≠ 0 := hPs.ne'
  have hmul : tRef * (PB / Ps) / PB = tRef / Ps := by field_simp
  rw [hmul, fract_sub_fract]
  have hsub : tRef / Ps - (tRef / Ps - τ) = τ := by ring
  rw [hsub]
  exact Int.fract_eq_self.mpr ⟨hτ0, hτ1⟩

/-- The forward orbit count recovers `n` from `nativePeriod PB n r`. -/
theorem vernierN_native {PB r : ℝ} {n : ℕ}
    (hPB : 0 < PB) (hr0 : 0 ≤ r) (hr1 : r < 1) (hnr : 0 < (n : ℝ) + r) :
    vernierN PB (nativePeriod PB n r) = n := by
  simp only [vernierN, nativePeriod]
  have hPB0 : PB ≠ 0 := hPB.ne'
  have hnr0 : (n : ℝ) + r ≠ 0 := hnr.ne'
  have hdiv : PB / (PB / ((n : ℝ) + r)) = (n : ℝ) + r := by field_simp
  rw [hdiv, Nat.floor_eq_iff hnr.le]
  exact ⟨by linarith, by linarith⟩

/-- The forward fractional advance recovers `r ∈ [0, 1)` from `nativePeriod PB n r`. -/
theorem vernierR_native {PB r : ℝ} {n : ℕ}
    (hPB : 0 < PB) (hr0 : 0 ≤ r) (hr1 : r < 1) (hnr : 0 < (n : ℝ) + r) :
    vernierR PB (nativePeriod PB n r) = r := by
  simp only [vernierR, nativePeriod]
  have hPB0 : PB ≠ 0 := hPB.ne'
  have hnr0 : (n : ℝ) + r ≠ 0 := hnr.ne'
  have hdiv : PB / (PB / ((n : ℝ) + r)) = (n : ℝ) + r := by field_simp
  rw [hdiv, add_comm, Int.fract_add_natCast]
  exact Int.fract_eq_self.mpr ⟨hr0, hr1⟩

/-- The forward phase map recovers `φ_c ∈ [0, 1)` from `(nativePeriod, nativeTau)`. -/
theorem vernierPhi_native {tRef PB r φc : ℝ} {n : ℕ}
    (hPB : 0 < PB) (hnr : 0 < (n : ℝ) + r) (hφ0 : 0 ≤ φc) (hφ1 : φc < 1) :
    vernierPhi tRef (nativePeriod PB n r) (nativeTau tRef PB n r φc) = φc := by
  simp only [vernierPhi, nativePeriod, nativeTau]
  have hPB0 : PB ≠ 0 := hPB.ne'
  have hnr0 : (n : ℝ) + r ≠ 0 := hnr.ne'
  have hdiv : tRef / (PB / ((n : ℝ) + r)) = tRef * ((n : ℝ) + r) / PB := by field_simp
  rw [hdiv, fract_sub_fract]
  have hsub : tRef * ((n : ℝ) + r) / PB - (tRef * ((n : ℝ) + r) / PB - φc) = φc := by ring
  rw [hsub]
  exact Int.fract_eq_self.mpr ⟨hφ0, hφ1⟩

/-! ### Stroboscopic mid-transit phase invariance (Eq. (5)) -/

/-- Stroboscopic mid-transit phase advances by `(E - Ec) * r (mod 1)` between epochs. -/
theorem stroboscopic_phase_eq {PB Ps T0 τ : ℝ} {E Ec : ℤ}
    (hPB : 0 < PB) (hPs : 0 < Ps) :
    vernierPhi (tMid T0 PB E) Ps τ =
      Int.fract (vernierPhi (tMid T0 PB Ec) Ps τ + ((E - Ec : ℤ) : ℝ) * vernierR PB Ps) := by
  simp only [vernierPhi, tMid, vernierR]
  have hPB0 : PB ≠ 0 := hPB.ne'
  have hPs0 : Ps ≠ 0 := hPs.ne'
  rw [show Int.fract ((T0 + (Ec : ℝ) * PB) / Ps - τ) + ((E - Ec : ℤ) : ℝ) * Int.fract (PB / Ps) =
      ((T0 + (Ec : ℝ) * PB) / Ps - τ - (⌊(T0 + (Ec : ℝ) * PB) / Ps - τ⌋ : ℤ)) +
      ((E - Ec : ℤ) : ℝ) * (PB / Ps - (⌊PB / Ps⌋ : ℤ)) by simp only [Int.fract]]
  have hrw :
      ((T0 + (Ec : ℝ) * PB) / Ps - τ - (⌊(T0 + (Ec : ℝ) * PB) / Ps - τ⌋ : ℤ)) +
      ((E - Ec : ℤ) : ℝ) * (PB / Ps - (⌊PB / Ps⌋ : ℤ)) =
      ((T0 + (E : ℝ) * PB) / Ps - τ) +
      ((-(⌊(T0 + (Ec : ℝ) * PB) / Ps - τ⌋ + (E - Ec) * ⌊PB / Ps⌋) : ℤ) : ℝ) := by
    push_cast
    field_simp
    ring
  rw [hrw, Int.fract_add_intCast]

/-- In vernier coordinates, the stroboscopic phase transition is manifestly independent of `n`. -/
theorem stroboscopic_phase_eq_vernier {PB T0 r φc : ℝ} {E Ec : ℤ} {n : ℕ}
    (hPB : 0 < PB) (hnr : 0 < (n : ℝ) + r) :
    vernierPhi (tMid T0 PB E) (nativePeriod PB n r) (nativeTau (tMid T0 PB Ec) PB n r φc) =
      Int.fract (φc + ((E - Ec : ℤ) : ℝ) * r) := by
  simp only [vernierPhi, nativePeriod, nativeTau, tMid]
  have hPB0 : PB ≠ 0 := hPB.ne'
  have hnr0 : (n : ℝ) + r ≠ 0 := hnr.ne'
  have hdiv :
      (T0 + (E : ℝ) * PB) / (PB / ((n : ℝ) + r)) =
      (T0 + (E : ℝ) * PB) * ((n : ℝ) + r) / PB := by
    field_simp
  rw [hdiv, fract_sub_fract]
  have hrw :
      (T0 + (E : ℝ) * PB) * ((n : ℝ) + r) / PB -
      ((T0 + (Ec : ℝ) * PB) * ((n : ℝ) + r) / PB - φc) =
      (φc + ((E - Ec : ℤ) : ℝ) * r) + (((E - Ec) * (n : ℤ) : ℤ) : ℝ) := by
    push_cast
    field_simp
    ring
  rw [hrw, Int.fract_add_intCast]

/-! ### Discrete marginal proposal `orbitProposal` (Eq. (15)) -/

/-- The proposal normalisation constant `Q = 1/n_min - 1/(n_max + 1)` is strictly positive. -/
theorem orbitProposalNorm_pos {nMin nMax : ℕ} (hMin : 1 ≤ nMin) (hLe : nMin ≤ nMax) :
    0 < orbitProposalNorm nMin nMax := by
  simp only [orbitProposalNorm]
  have hnMin : (0 : ℝ) < (nMin : ℝ) := by exact_mod_cast (Nat.succ_le_iff.mp hMin)
  have hlt : (nMin : ℝ) < (nMax : ℝ) + 1 := by
    have h : (nMin : ℝ) ≤ (nMax : ℝ) := by exact_mod_cast hLe
    linarith
  exact sub_pos.mpr (one_div_lt_one_div_of_lt hnMin hlt)

/-- Each discrete proposal probability `q(n)` is strictly positive on `[n_min, n_max]`. -/
theorem orbitProposal_pos {nMin nMax n : ℕ}
    (hMin : 1 ≤ nMin) (hnLo : nMin ≤ n) (hnHi : n ≤ nMax) :
    0 < orbitProposal nMin nMax n := by
  simp only [orbitProposal]
  have hQ : 0 < orbitProposalNorm nMin nMax := orbitProposalNorm_pos hMin (hnLo.trans hnHi)
  have hn : (0 : ℝ) < (n : ℝ) := by exact_mod_cast (Nat.succ_le_iff.mp (hMin.trans hnLo))
  have hnum : 0 < (1 : ℝ) / (n : ℝ) - (1 : ℝ) / ((n : ℝ) + 1) :=
    sub_pos.mpr (one_div_lt_one_div_of_lt hn (by linarith))
  exact div_pos hnum hQ

private lemma sum_Icc_telescope (a b : ℕ) (h : a ≤ b) :
    ∑ n ∈ Finset.Icc a b, ((1 : ℝ) / (n : ℝ) - (1 : ℝ) / ((n : ℝ) + 1)) =
      (1 : ℝ) / (a : ℝ) - (1 : ℝ) / ((b : ℝ) + 1) := by
  induction b, h using Nat.le_induction with
  | base =>
    simp
  | succ k hk ih =>
    rw [Finset.sum_Icc_succ_top (by omega), ih]
    push_cast
    ring

/-- The discrete proposal probabilities sum to `1` over `Finset.Icc nMin nMax`. -/
theorem orbitProposal_sum_eq_one {nMin nMax : ℕ} (hMin : 1 ≤ nMin) (hLe : nMin ≤ nMax) :
    ∑ n ∈ Finset.Icc nMin nMax, orbitProposal nMin nMax n = 1 := by
  simp only [orbitProposal, ← Finset.sum_div]
  rw [sum_Icc_telescope nMin nMax hLe]
  have hQ : orbitProposalNorm nMin nMax ≠ 0 := (orbitProposalNorm_pos hMin hLe).ne'
  exact div_self hQ

/-- Cumulative distribution function of the discrete marginal proposal `orbitProposal`. -/
noncomputable def orbitCDF (nMin nMax k : ℕ) : ℝ :=
  ∑ n ∈ Finset.Icc nMin k, orbitProposal nMin nMax n

/-- Closed form of the discrete proposal CDF for `n_min ≤ k`. -/
theorem orbitCDF_eq_closed_form {nMin nMax k : ℕ} (hk : nMin ≤ k) :
    orbitCDF nMin nMax k =
      ((1 : ℝ) / (nMin : ℝ) - (1 : ℝ) / ((k : ℝ) + 1)) / orbitProposalNorm nMin nMax := by
  simp only [orbitCDF, orbitProposal, ← Finset.sum_div]
  rw [sum_Icc_telescope nMin k hk]

/-- The discrete proposal CDF equals `1` at `n_max`. -/
theorem orbitCDF_top_eq_one {nMin nMax : ℕ} (hMin : 1 ≤ nMin) (hLe : nMin ≤ nMax) :
    orbitCDF nMin nMax nMax = 1 :=
  orbitProposal_sum_eq_one hMin hLe

/-- The discrete proposal CDF is strictly increasing on `Set.Icc nMin nMax`. -/
theorem orbitCDF_strictMono {nMin nMax : ℕ} (hMin : 1 ≤ nMin) (hLe : nMin ≤ nMax) :
    StrictMonoOn (orbitCDF nMin nMax) (Set.Icc nMin nMax) := by
  intro a ha b hb hab
  rw [orbitCDF_eq_closed_form ha.1, orbitCDF_eq_closed_form hb.1]
  have hQ : 0 < orbitProposalNorm nMin nMax := orbitProposalNorm_pos hMin hLe
  apply div_lt_div_of_pos_right _ hQ
  have ha1 : (0 : ℝ) < (a : ℝ) + 1 := by positivity
  have hab' : (a : ℝ) + 1 < (b : ℝ) + 1 := by
    have : (a : ℝ) < (b : ℝ) := by exact_mod_cast hab
    linarith
  have hinv : (1 : ℝ) / ((b : ℝ) + 1) < (1 : ℝ) / ((a : ℝ) + 1) :=
    one_div_lt_one_div_of_lt ha1 hab'
  linarith

/-- Each CDF step interval `[F(n-1), F(n))` has width `orbitProposal nMin nMax n`. -/
theorem orbitCDF_step_width {nMin nMax n : ℕ}
    (hMin : 1 ≤ nMin) (hnLo : nMin ≤ n) :
    orbitCDF nMin nMax n - orbitCDF nMin nMax (n - 1) = orbitProposal nMin nMax n := by
  simp only [orbitCDF]
  have hsplit : Finset.Icc nMin n = insert n (Finset.Icc nMin (n - 1)) := by
    ext x
    simp only [Finset.mem_Icc, Finset.mem_insert]
    omega
  rw [hsplit, Finset.sum_insert (by simp; omega)]
  ring

/-- The half-open CDF step intervals `[F(n-1), F(n))` are pairwise disjoint on `[n_min, n_max]`. -/
theorem orbitCDF_Ico_pairwiseDisjoint {nMin nMax : ℕ} (hMin : 1 ≤ nMin) (hLe : nMin ≤ nMax) :
    (Finset.Icc nMin nMax : Set ℕ).PairwiseDisjoint
      (fun n => Set.Ico (orbitCDF nMin nMax (n - 1)) (orbitCDF nMin nMax n)) := by
  intro a ha b hb hab
  rw [Function.onFun, Set.disjoint_iff]
  rintro x ⟨hxA, hxB⟩
  have ha' : a ∈ Finset.Icc nMin nMax := ha
  have hb' : b ∈ Finset.Icc nMin nMax := hb
  simp only [Finset.mem_Icc] at ha' hb'
  have hmono : ∀ u v : ℕ, nMin ≤ u → u ≤ v → v ≤ nMax →
      orbitCDF nMin nMax u ≤ orbitCDF nMin nMax v := by
    intro u v hu huv hv
    rcases huv.eq_or_lt with rfl | hlt
    · exact le_rfl
    · exact (orbitCDF_strictMono hMin hLe ⟨hu, huv.trans hv⟩ ⟨hu.trans huv, hv⟩ hlt).le
  rcases lt_or_gt_of_ne hab with hlt | hgt
  · have hle : orbitCDF nMin nMax a ≤ orbitCDF nMin nMax (b - 1) :=
      hmono a (b - 1) ha'.1 (by omega) (by omega)
    linarith [hxA.2, hxB.1]
  · have hle : orbitCDF nMin nMax b ≤ orbitCDF nMin nMax (a - 1) :=
      hmono b (a - 1) hb'.1 (by omega) (by omega)
    linarith [hxB.2, hxA.1]

/-- The half-open CDF step intervals `[F(n-1), F(n))` partition `[0, 1)`. -/
theorem orbitCDF_Ico_biUnion {nMin nMax : ℕ} (hMin : 1 ≤ nMin) (hLe : nMin ≤ nMax) :
    (⋃ n ∈ Finset.Icc nMin nMax,
      Set.Ico (orbitCDF nMin nMax (n - 1)) (orbitCDF nMin nMax n)) = Set.Ico 0 1 := by
  have hzero : orbitCDF nMin nMax (nMin - 1) = 0 := by
    simp only [orbitCDF]
    have hemp : Finset.Icc nMin (nMin - 1) = ∅ := by
      ext x
      simp only [Finset.mem_Icc, Finset.notMem_empty, iff_false]
      omega
    rw [hemp, Finset.sum_empty]
  have hnonneg : ∀ k : ℕ, orbitCDF nMin nMax k ≥ 0 := by
    intro k
    by_cases h : k < nMin
    · simp only [orbitCDF]
      have hemp : Finset.Icc nMin k = ∅ := by
        ext x; simp only [Finset.mem_Icc, Finset.notMem_empty, iff_false]; omega
      rw [hemp, Finset.sum_empty]
    · by_cases htop : k ≤ nMax
      · simp only [orbitCDF]
        exact Finset.sum_nonneg fun n hn =>
          (orbitProposal_pos hMin (Finset.mem_Icc.mp hn).1
            ((Finset.mem_Icc.mp hn).2.trans htop)).le
      · push Not at h htop
        rw [orbitCDF_eq_closed_form h]
        have hQ : 0 < orbitProposalNorm nMin nMax := orbitProposalNorm_pos hMin hLe
        apply div_nonneg _ hQ.le
        have hnMin : (0 : ℝ) < (nMin : ℝ) := by exact_mod_cast (Nat.succ_le_iff.mp hMin)
        have hle' : (nMin : ℝ) ≤ (k : ℝ) + 1 := by
          have : (nMin : ℝ) ≤ (k : ℝ) := by exact_mod_cast h
          linarith
        exact sub_nonneg.mpr (one_div_le_one_div_of_le hnMin hle')
  ext x
  simp only [Set.mem_iUnion, Finset.mem_Icc, Set.mem_Ico]
  constructor
  · rintro ⟨n, ⟨hnLo, hnHi⟩, hxLo, hxHi⟩
    refine ⟨(hnonneg (n - 1)).trans hxLo, hxHi.trans_le ?_⟩
    rw [← orbitCDF_top_eq_one hMin hLe]
    rcases hnHi.eq_or_lt with rfl | hlt
    · exact le_rfl
    · exact (orbitCDF_strictMono hMin hLe ⟨hnLo, hnHi⟩ ⟨hLe, le_rfl⟩ hlt).le
  · rintro ⟨hx0, hx1⟩
    suffices h : ∀ k : ℕ, nMin ≤ k → k ≤ nMax → x < orbitCDF nMin nMax k →
        ∃ n, (nMin ≤ n ∧ n ≤ k) ∧ orbitCDF nMin nMax (n - 1) ≤ x ∧ x < orbitCDF nMin nMax n by
      obtain ⟨n, ⟨hnLo, hnHi⟩, hxI⟩ := h nMax hLe le_rfl
        (by rwa [orbitCDF_top_eq_one hMin hLe])
      exact ⟨n, ⟨hnLo, hnHi⟩, hxI⟩
    intro k hkLo hkHi hxk
    induction k, hkLo using Nat.le_induction with
    | base =>
      exact ⟨nMin, ⟨le_rfl, le_rfl⟩, by rwa [hzero], hxk⟩
    | succ m hm ih =>
      by_cases hxm : x < orbitCDF nMin nMax m
      · obtain ⟨n, ⟨hnLo, hnHi⟩, hxI⟩ := ih (Nat.le_of_succ_le hkHi) hxm
        exact ⟨n, ⟨hnLo, Nat.le_succ_of_le hnHi⟩, hxI⟩
      · exact ⟨m + 1, ⟨Nat.le_succ_of_le hm, le_rfl⟩, by simpa using not_lt.mp hxm, hxk⟩

end Pandora.Vernier
