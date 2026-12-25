import Mathlib.Basic.Real.Basic
import Mathlib.Tactic

/-!
# Sparse χ² and Log-Likelihood Deficit Identities

Formalises the exact sparse `χ²` and Gaussian log-likelihood deficit identities
from Pandora 2 (Paper App. C.3, Eq. (C.4); `kernel.py:35-40`, `kernel.py:149-153`).
-/

namespace Pandora.Forward

/-- Per-cadence `χ²` deficit identity: writing `D = 1 - f`, `invVar = invErr²`,
and `linTerm = 2 (1 - y) invErr²`,
`((f - y) * invErr)² - ((1 - y) * invErr)² = D * (invVar * D - linTerm)`. -/
theorem chi2_term_deficit (f y invErr : ℝ) :
    let D := 1 - f
    let invVar := invErr ^ 2
    let linTerm := 2 * (1 - y) * invErr ^ 2
    ((f - y) * invErr) ^ 2 - ((1 - y) * invErr) ^ 2 = D * (invVar * D - linTerm) := by
  dsimp only
  ring

/-- Sparse `χ²` decomposition over a finite cadence set `S` with active window `W ⊆ S`
outside which the model flux is identically unity (Paper App. C.3 Eq. (C.4)). -/
theorem sparse_chi2_eq {ι : Type*} [DecidableEq ι] {S W : Finset ι} (hWS : W ⊆ S)
    (f y invErr : ι → ℝ) (hunit : ∀ j ∈ S \ W, f j = 1) :
    ∑ j ∈ S, ((f j - y j) * invErr j) ^ 2
      = (∑ j ∈ S, ((1 - y j) * invErr j) ^ 2)
        + ∑ j ∈ W, (1 - f j) * (invErr j ^ 2 * (1 - f j) - 2 * (1 - y j) * invErr j ^ 2) := by
  rw [← Finset.sum_sdiff hWS (f := fun j => ((f j - y j) * invErr j) ^ 2),
      ← Finset.sum_sdiff hWS (f := fun j => ((1 - y j) * invErr j) ^ 2)]
  have hsdiff :
      ∑ j ∈ S \ W, ((f j - y j) * invErr j) ^ 2 =
        ∑ j ∈ S \ W, ((1 - y j) * invErr j) ^ 2 :=
    Finset.sum_congr rfl fun j hj => by rw [hunit j hj]
  rw [hsdiff]
  have hW :
      ∑ j ∈ W, ((f j - y j) * invErr j) ^ 2 =
        (∑ j ∈ W, ((1 - y j) * invErr j) ^ 2) +
          ∑ j ∈ W, (1 - f j) * (invErr j ^ 2 * (1 - f j) - 2 * (1 - y j) * invErr j ^ 2) := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by
      have h := chi2_term_deficit (f j) (y j) (invErr j)
      dsimp only at h
      linarith
  rw [hW]
  ring

/-- Sparse Gaussian log-likelihood identity corresponding to `-(1 / 2) * χ²`. -/
theorem sparse_loglike_eq {ι : Type*} [DecidableEq ι] {S W : Finset ι} (hWS : W ⊆ S)
    (f y invErr : ι → ℝ) (hunit : ∀ j ∈ S \ W, f j = 1) :
    -(1 / 2 : ℝ) * ∑ j ∈ S, ((f j - y j) * invErr j) ^ 2
      = -(1 / 2 : ℝ) * (∑ j ∈ S, ((1 - y j) * invErr j) ^ 2)
        - (1 / 2 : ℝ) *
          ∑ j ∈ W, (1 - f j) * (invErr j ^ 2 * (1 - f j) - 2 * (1 - y j) * invErr j ^ 2) := by
  rw [sparse_chi2_eq hWS f y invErr hunit]
  ring

end Pandora.Forward
