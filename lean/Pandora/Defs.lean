import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
# Shared Mathematical Definitions for Pandora 2

All definitions in this file correspond directly to `/astro/papers/pandora2/paper.tex`
(Sects. 2–5 and Appendices A–C) and the implementation in `pandoramoon/`
(`reparam.py`, `sampling.py`, `ellipse.py`, `kernel.py`, `eclipse.py`).
Angles (`Ω`, `ω`, `i`, `θ`, `E`) are in radians; times and periods are in days
with `DAY > 0` seconds per day and gravitational constant `G > 0`.
-/

namespace Pandora

/-- Barycentric mid-transit time at integer transit epoch `E` (Eq. (2), `reparam.py:88`). -/
noncomputable def tMid (T0 PB : ℝ) (E : ℤ) : ℝ :=
  T0 + (E : ℝ) * PB

/-- Reference-transit satellite phase `φ_c ∈ [0, 1)` (Eq. (3), `reparam.py:122-123`). -/
noncomputable def vernierPhi (tRef Ps τ : ℝ) : ℝ :=
  Int.fract (tRef / Ps - τ)

/-- Fractional phase advance `r ∈ [0, 1)` per planetary orbit (Eq. (3), `reparam.py:118-120`). -/
noncomputable def vernierR (PB Ps : ℝ) : ℝ :=
  Int.fract (PB / Ps)

/-- Integer orbit count `n = ⌊P_B / P_s⌋` (Eq. (3), `reparam.py:119`). -/
noncomputable def vernierN (PB Ps : ℝ) : ℕ :=
  Nat.floor (PB / Ps)

/-- Inverse vernier map: satellite period `P_s = P_B / (n + r)` (Eq. (4), `reparam.py:87`). -/
noncomputable def nativePeriod (PB : ℝ) (n : ℕ) (r : ℝ) : ℝ :=
  PB / ((n : ℝ) + r)

/-- Inverse vernier map: native phase `τ = (t_ref (n + r) / P_B - φ_c) mod 1`
(Eq. (4), `reparam.py:89-90`). -/
noncomputable def nativeTau (tRef PB : ℝ) (n : ℕ) (r φc : ℝ) : ℝ :=
  Int.fract (tRef * ((n : ℝ) + r) / PB - φc)

/-- Normalisation constant `Q = 1/n_min - 1/(n_max + 1)` of the discrete proposal
(Eq. (15), `reparam.py:64`). -/
noncomputable def orbitProposalNorm (nMin nMax : ℕ) : ℝ :=
  (1 : ℝ) / (nMin : ℝ) - (1 : ℝ) / ((nMax : ℝ) + 1)

/-- Discrete marginal proposal `q(n) = (1/n - 1/(n+1)) / Q` (Eq. (15), `reparam.py:63-64`). -/
noncomputable def orbitProposal (nMin nMax n : ℕ) : ℝ :=
  ((1 : ℝ) / (n : ℝ) - (1 : ℝ) / ((n : ℝ) + 1)) / orbitProposalNorm nMin nMax

/-- Conditional prior density `π(r | n) = n(n + 1) / (n + r)^2` on `r ∈ [0, 1)`
(Eq. (A.4), `reparam.py:93`). -/
noncomputable def vernierCondPriorR (n : ℕ) (r : ℝ) : ℝ :=
  (n : ℝ) * ((n : ℝ) + 1) / ((n : ℝ) + r) ^ 2

/-- Importance weight `w(r, n | P_B)` for a general satellite period prior density `πP`,
restricted to `[P_lo, P_max]` (Eq. (16) for `πP = fun _ => 1 / P_max`, and
`sampling.py:295-303` for general priors). -/
noncomputable def vernierWeight (πP : ℝ → ℝ) (PB P_lo P_max : ℝ)
    (nMin nMax n : ℕ) (r : ℝ) : ℝ :=
  if P_lo ≤ nativePeriod PB n r ∧ nativePeriod PB n r ≤ P_max then
    πP (nativePeriod PB n r) * PB * orbitProposalNorm nMin nMax * vernierCondPriorR n r
  else 0

/-- Satellite semi-major axis in units of `R_star` from Kepler's third law
(Eq. (10), `kernel.py:166-169`). -/
noncomputable def keplerSemiMajor (G DAY Rstar Mtot Ps : ℝ) : ℝ :=
  (G * Mtot * (Ps * DAY / (2 * Real.pi)) ^ 2) ^ ((1 : ℝ) / 3) / Rstar

/-- Contact orbital period in days where `a_s = rSum` in `R_star` units
(App. A.3, `reparam.py:35-40`). -/
noncomputable def contactPeriod (G DAY Rstar rSum Mtot : ℝ) : ℝ :=
  2 * Real.pi * Real.sqrt ((rSum * Rstar) ^ 3 / (G * Mtot)) / DAY

/-- Sky-plane unit orbital vector for a circular orbit (`ellipse.py:25-26`),
with angles `Ω`, `i`, and orbital phase angle `θ = 2π(t/P_s - τ)` in radians. -/
noncomputable def circSkyVec (Ω i θ : ℝ) : ℝ × ℝ :=
  (Real.cos Ω * Real.cos θ - Real.sin Ω * Real.sin θ * Real.cos i,
   Real.sin Ω * Real.cos θ + Real.cos Ω * Real.sin θ * Real.cos i)

/-- Sky-plane orbital projection axes `((ax, ay), (bx, by))` for an eccentric orbit
(`ellipse.py:746-749`). -/
noncomputable def orbitAxes (Ω ω i : ℝ) : (ℝ × ℝ) × (ℝ × ℝ) :=
  ((Real.cos Ω * Real.cos ω - Real.sin Ω * Real.cos i * Real.sin ω,
    Real.sin Ω * Real.cos ω + Real.cos Ω * Real.cos i * Real.sin ω),
   (-Real.cos Ω * Real.sin ω - Real.sin Ω * Real.cos i * Real.cos ω,
    -Real.sin Ω * Real.sin ω + Real.cos Ω * Real.cos i * Real.cos ω))

/-- Sky-plane relative position vector (in units of `a_s`) for an eccentric orbit
with eccentricity `e` and eccentric anomaly `E` (`ellipse.py:879-882`). -/
noncomputable def eccSkyVec (Ω ω i e E : ℝ) : ℝ × ℝ :=
  let axes := orbitAxes Ω ω i
  let X := Real.cos E - e
  let Y := Real.sqrt (1 - e ^ 2) * Real.sin E
  (axes.1.1 * X + axes.2.1 * Y, axes.1.2 * X + axes.2.2 * Y)

/-- Conservative spatial culling reach on `|x_B|` in units of `R_star`
(Eq. (C.1), `kernel.py:276-281`, exact real threshold without float round-off margin). -/
noncomputable def cullReach (rP rS aS eS : ℝ) : ℝ :=
  1 + max rP rS + aS * (1 + eS)

/-- Kipping (2013) quadratic limb-darkening reparametrisation `(q1, q2) ↦ (u1, u2)`
(`sampling.py:279-281`). -/
noncomputable def kippingLD (q1 q2 : ℝ) : ℝ × ℝ :=
  (2 * Real.sqrt q1 * q2, Real.sqrt q1 * (1 - 2 * q2))

end Pandora
