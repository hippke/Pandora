# Pandora 2 Lean 4 Statement-by-Statement Traceability & Audit

**Paper:** *Exomoon searches in stellar light curves within seconds using vernier coordinates* (Hippke & Heller 2026, arXiv:2612.24953)
**Code:** [`pandoramoon/`](../../pandoramoon/)
**Toolchain:** `leanprover/lean4:v4.37.0-rc1`, Mathlib `v4.37.0-rc1`, TauCeti `d513b846`
**Audit command:** `cd lean && lake build Pandora && lake env lean scripts/audit_axioms.lean`
**Audit result:** `111` audited declarations (`86` theorems), `0` `sorry`, `0` `native_decide`, `0` custom axioms (`{propext, Classical.choice, Quot.sound}` only), `0` warnings (`warningAsError = true`).

---

## 1. Statement-by-Statement Map

### Track 1 — Vernier Coordinates, Stroboscopic Invariance & Orbit-Count Bounds
| Paper / Code Reference | Lean Theorem | File |
|---|---|---|
| Sect. 2.2 Eqs. (3)–(4), `reparam.py`: inverse–forward bijection $(P_s,\tau)\leftrightarrow(\varphi_c,r,n)$ | `nativePeriod_vernier`, `nativeTau_vernier`, `vernierN_native`, `vernierR_native`, `vernierPhi_native` | `Pandora/Vernier/Coords.lean` |
| Sect. 2.2 Eq. (5): mid-transit phase $\varphi_E \equiv \varphi_c + (E-E_c)r \pmod 1$ independent of $n$ | `stroboscopic_phase_eq`, `stroboscopic_phase_eq_vernier` | `Pandora/Vernier/Coords.lean` |
| Sect. 3 Eq. (15), `reparam.py:62-66`: positivity, normalisation $\sum_{n=n_{\min}}^{n_{\max}} q(n)=1$, closed-form CDF & partition of $[0,1)$ | `orbitProposalNorm_pos`, `orbitProposal_pos`, `orbitProposal_sum_eq_one`, `orbitCDF_eq_closed_form`, `orbitCDF_top_eq_one`, `orbitCDF_strictMono`, `orbitCDF_step_width`, `orbitCDF_Ico_pairwiseDisjoint`, `orbitCDF_Ico_biUnion` | `Pandora/Vernier/Coords.lean` |
| App. A.3, `sampling.py:559,588-589`: $n_{\min}\ge 1$ under $P_{\max}\le P_B^{\min}$ and exact coverage of $[P_{\rm lo}, P_{\max}]$ by $[n_{\min}, n_{\max}]$ | `nMin_pos`, `bounds_le`, `orbitCount_mem_Icc` | `Pandora/Vernier/Bounds.lean` |
| App. A.3, `reparam.py:35-40`, `kernel.py:166-184`: exact contact period, monotonicity in $(R_\star, r_p+r_s, M_p+M_s)$ (smallest $R_\star$), and unphysicality $a_s(1-e_s) < r_p+r_s$ below $P_{\rm contact}$ and $0.6\,P_{\rm contact}$ | `keplerSemiMajor_contactPeriod`, `contactPeriod_mono_box`, `keplerSemiMajor_lt_contact_of_lt`, `keplerSemiMajor_lt_contact_of_lt_three_fifths` | `Pandora/Vernier/Bounds.lean` |

### Track 2 — Jacobian, Importance Weight, Exact Evidence & Posterior Preservation
| Paper / Code Reference | Lean Theorem | File |
|---|---|---|
| App. A.1 Eq. (A.1): $\partial P_s/\partial r = -P_B/(n+r)^2$ and triangular Jacobian $|\det J| = P_B/(n+r)^2 = P_s^2/P_B$ | `hasDerivAt_nativePeriod`, `jacobian_det_vernier` | `Pandora/Vernier/Weight.lean` |
| Sect. 3, App. A.1–A.2 Eqs. (A.2)–(A.4): conditional prior normalisation and flatness $n/(n+1)\le\pi(r\mid n)\le(n+1)/n$ ($\le 1/n$, giving $\le 1/7\approx 14.3\%$ for $n\ge 7$ and $\le 2\%$ for $n\ge 50$) | `vernierCondPriorR_bounds`, `abs_vernierCondPriorR_sub_one_le`, `vernierCondPriorR_flat_n7`, `vernierCondPriorR_flat_n50`, `integral_inv_sq_unit`, `integral_vernierCondPriorR` | `Pandora/Vernier/Weight.lean` |
| App. A.2: direct conditional inversion $r(u_r)=u_r n/(n+1-u_r)$ and exact drift formula | `integral_vernierCondPriorR_condInvR`, `condInvR_sub_self` | `Pandora/Vernier/Weight.lean` |
| Sect. 3 Eq. (16), `sampling.py:295-303`: proposal–weight cancellation for general period priors $\pi_P$ | `orbitProposal_mul_vernierWeight` | `Pandora/Vernier/Weight.lean` |
| App. A.2: periodic phase-shift invariance and per-plateau 1D change of variables | `integral_fract_shift`, `setIntegral_nativePeriod_plateau` | `Pandora/Vernier/Evidence.lean` |
| Sect. 3, App. A.2 Eq. (A.5), `sampling.py:295-303,1020-1060`: exact restricted evidence $Z'$, full evidence $Z' + F\,Z_{\rm planet} = Z$, uniform specialisation ($F = P_{\rm lo}/P_{\max}$), and posterior expectation preservation via `TauCeti.MeasureTheory.integral_withDensity_ofReal` | `vernier_evidence_eq_restricted`, `vernier_evidence_add_excluded`, `vernier_posterior_withDensity_eq`, `uniform_vernier_evidence_add_excluded` | `Pandora/Vernier/Evidence.lean` |
| App. A.4: unweighted ($w\equiv 1$) implied period density $q(n)\,P_B/P_s^2$ | `unweighted_period_density` | `Pandora/Vernier/Evidence.lean` |

### Track 3 — Orbital Symmetries & Node–Phase Double Cover
| Paper / Code Reference | Lean Theorem | File |
|---|---|---|
| Sect. 4, App. B.1, `ellipse.py:25-26`: circular invariance under $(\Omega_s+\pi, \theta+\pi)$ and $(\Omega_s+\pi, \tau\pm\tfrac12)$ | `circSkyVec_add_pi_add_pi`, `circSkyVec_add_pi_sub_pi`, `circSkyVec_phase_shift_half`, `circSkyVec_phase_shift_add_half` | `Pandora/Symmetry/DoubleCover.lean` |
| App. B.1, `ellipse.py:746-749,879-882`: eccentric invariance under $(\Omega_s+\pi, \omega_s+\pi)$ at fixed $\tau$, circular limit at $e=0,\omega=0$, and explicit counterexample showing $(\Omega_s+\pi, \tau+\tfrac12)$ fails for $e>0$ | `orbitAxes_add_pi_add_pi`, `eccSkyVec_add_pi_add_pi`, `eccSkyVec_zero_eq_circSkyVec`, `eccSkyVec_half_phase_not_invariant` | `Pandora/Symmetry/DoubleCover.lean` |
| App. B.1 Eq. (B.1), `reparam.py:43-51`: double-cover evidence equality and folded posterior preservation (via `TauCeti.setIntegral_prod_Ico_sub_add_of_periodic`) | `doubleCover_integral_eq`, `doubleCover_fold_expectation_eq` | `Pandora/Symmetry/DoubleCover.lean` |
| App. B.2: edge-on ($i_s=\pi/2$) circular mirror symmetry $\theta\mapsto -\theta$ | `circSkyVec_edgeOn_eq`, `circSkyVec_edgeOn_fst`, `circSkyVec_edgeOn_neg` | `Pandora/Symmetry/DoubleCover.lean` |

### Track 4 — Accelerated Forward-Model Soundness & Sparse $\chi^2$
| Paper / Code Reference | Lean Theorem | File |
|---|---|---|
| App. C.2, `ellipse.py`: sky-plane projection norm bounds for circular ($|\mathbf{v}|\in[|\cos i|, 1]$) and eccentric orbits ($|\mathbf{v}|\in[(1-e)|\cos i|, 1+e]$) | `circSkyVec_norm_sq`, `circSkyVec_norm_sq_le_one`, `circSkyVec_norm_sq_ge_cos_sq`, `eccSkyVec_norm_sq`, `eccSkyVec_norm_sq_le_one_add_sq`, `eccSkyVec_norm_sq_ge_one_sub_sq_cos_sq` | `Pandora/Forward/Culling.lean` |
| App. C.2 Eq. (C.1), `kernel.py:263-281`: orbit-culling soundness ($|x_B|\ge 1+\max(r_p,r_s)+a_s(1+e_s)\implies z_p\ge 1+r_p$ and $z_s\ge 1+r_s$) | `cullReach_planet_out_of_transit`, `cullReach_moon_out_of_transit`, `cullReach_planet_out_of_transit_circ`, `cullReach_moon_out_of_transit_circ`, `cullReach_planet_out_of_transit_ecc`, `cullReach_moon_out_of_transit_ecc` | `Pandora/Forward/Culling.lean` |
| App. C.2 Eq. (C.2): binary-search time-window equivalence | `binary_search_window_iff` | `Pandora/Forward/Culling.lean` |
| App. C.2 Eq. (C.3), `eclipse.py:54-71`: mutual-eclipse impossibility bound for circular and eccentric orbits | `eclipse_impossible_circular_sound`, `eclipse_impossible_eccentric_sound` | `Pandora/Forward/Culling.lean` |
| App. C.3 Eq. (C.4), `kernel.py:35-40,149-153`: sparse $\chi^2$ and log-likelihood deficit identity | `chi2_term_deficit`, `sparse_chi2_eq`, `sparse_loglike_eq` | `Pandora/Forward/SparseChi2.lean` |

### Track 5 — Sampler & Photometric Helpers
| Paper / Code Reference | Lean Theorem | File |
|---|---|---|
| `sampling.py:274-281`: Kipping (2013) quadratic limb-darkening bijection onto physical triangle with $|\det J| = 1$ | `kippingLD_mem_physical_triangle`, `kippingLDInv_kippingLD`, `kippingLD_kippingLDInv`, `kippingLD_jacobian_det` | `Pandora/Sampling/Helpers.lean` |
| `sampling.py:764-785`: Horvitz–Thompson thinning (`_thin`) unbiasedness and deterministic retention of large weights | `htProb_pos`, `ht_single_unbiased`, `ht_expectation_unbiased`, `ht_large_weight` | `Pandora/Sampling/Helpers.lean` |
| `eclipse.py:89-92`: radical-line shared half-chord and circle–circle lens centroid $s = d A_m / (A_p + A_m)$ | `radical_line_half_chord_eq`, `lens_centroid_eq` | `Pandora/Sampling/Helpers.lean` |

---

## 2. Scope Boundaries & Code-Level Verification

- **What Lean certifies:** All exact real-number, trigonometric, algebraic, and measure-theoretic statements listed above, with zero `sorry` and only the three standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`).
- **What the Python test suite verifies (outside real-number Lean scope):**
  - Floating-point rounding and `fastmath=True` safety margins (`1e-6`, `1e-9`, `1e-12`) in `kernel.py`, `eclipse.py`, `grids.py`, and `ellipse.py`.
  - Numerical accuracy of the analytic three-circle overlap (`overlap_analytic.py`), elementary occultation series (`occult.py`), and Kepler solver against independent numerical integration.
  - Code-level equivalence between `pandora_loglike` and `pandora_loglike_planet` across the prior box for $P_s < P_{\rm lo}$ (verified by the 500-draw circular + eccentric property test in `tests/test_sampling.py` T15 to relative precision $\sim 10^{-14}$).
  - Truncated `Normal` priors on $R_\star$ reaching $0$: `sampling.py:569-573` uses the $10^{-15}$ quantile as the effective lower support, whereas the Lean bound assumes a strictly positive lower support $R_{\min} > 0$.
  - Standalone `reparam.py` alignment: during this formalisation audit, the missing `per_moon < P_LO` cut in standalone `Reparam.to_native` / `to_native_vec` was patched to match `sampling.py:_theta` and pinned by `tests/test_sampling.py` T15.
