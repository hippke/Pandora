import Pandora.Defs
import Pandora.Vernier.Coords
import Pandora.Vernier.Bounds
import Pandora.Vernier.Weight
import Pandora.Vernier.Evidence
import Pandora.Symmetry.DoubleCover
import Pandora.Forward.Culling
import Pandora.Forward.SparseChi2
import Pandora.Sampling.Helpers

/-!
# Headline Theorem Index for Pandora 2

Re-exports and checks the presence of every top-level theorem cited in
`/astro/papers/pandora2/paper.tex` (Sects. 2–5 and Appendices A–C) and
`pandoramoon/` (`reparam.py`, `sampling.py`, `ellipse.py`, `kernel.py`, `eclipse.py`).
-/

namespace Pandora.Theorems

-- Track 1: Vernier coordinates, stroboscopic invariance, proposal & orbit-count bounds
example := @Pandora.Vernier.nativePeriod_vernier
example := @Pandora.Vernier.nativeTau_vernier
example := @Pandora.Vernier.vernierN_native
example := @Pandora.Vernier.vernierR_native
example := @Pandora.Vernier.vernierPhi_native
example := @Pandora.Vernier.stroboscopic_phase_eq
example := @Pandora.Vernier.stroboscopic_phase_eq_vernier
example := @Pandora.Vernier.orbitProposalNorm_pos
example := @Pandora.Vernier.orbitProposal_pos
example := @Pandora.Vernier.orbitProposal_sum_eq_one
example := @Pandora.Vernier.orbitCDF_eq_closed_form
example := @Pandora.Vernier.orbitCDF_top_eq_one
example := @Pandora.Vernier.orbitCDF_strictMono
example := @Pandora.Vernier.orbitCDF_step_width
example := @Pandora.Vernier.orbitCDF_Ico_pairwiseDisjoint
example := @Pandora.Vernier.orbitCDF_Ico_biUnion
example := @Pandora.Vernier.nMin_pos
example := @Pandora.Vernier.bounds_le
example := @Pandora.Vernier.orbitCount_mem_Icc
example := @Pandora.Vernier.keplerSemiMajor_contactPeriod
example := @Pandora.Vernier.contactPeriod_mono_box
example := @Pandora.Vernier.keplerSemiMajor_lt_contact_of_lt
example := @Pandora.Vernier.keplerSemiMajor_lt_contact_of_lt_three_fifths

-- Track 2: Jacobian, importance weight, exact evidence & posterior preservation
example := @Pandora.Vernier.hasDerivAt_nativePeriod
example := @Pandora.Vernier.jacobian_det_vernier
example := @Pandora.Vernier.vernierCondPriorR_bounds
example := @Pandora.Vernier.abs_vernierCondPriorR_sub_one_le
example := @Pandora.Vernier.vernierCondPriorR_flat_n7
example := @Pandora.Vernier.vernierCondPriorR_flat_n50
example := @Pandora.Vernier.integral_inv_sq_unit
example := @Pandora.Vernier.integral_vernierCondPriorR
example := @Pandora.Vernier.integral_vernierCondPriorR_condInvR
example := @Pandora.Vernier.condInvR_sub_self
example := @Pandora.Vernier.orbitProposal_mul_vernierWeight
example := @Pandora.Vernier.integral_fract_shift
example := @Pandora.Vernier.setIntegral_nativePeriod_plateau
example := @Pandora.Vernier.vernier_evidence_eq_restricted
example := @Pandora.Vernier.vernier_evidence_add_excluded
example := @Pandora.Vernier.vernier_posterior_withDensity_eq
example := @Pandora.Vernier.uniform_vernier_evidence_add_excluded
example := @Pandora.Vernier.unweighted_period_density

-- Track 3: Orbital symmetries & node-phase double cover
example := @Pandora.Symmetry.circSkyVec_add_pi_add_pi
example := @Pandora.Symmetry.circSkyVec_phase_shift_half
example := @Pandora.Symmetry.circSkyVec_phase_shift_add_half
example := @Pandora.Symmetry.orbitAxes_add_pi_add_pi
example := @Pandora.Symmetry.eccSkyVec_add_pi_add_pi
example := @Pandora.Symmetry.eccSkyVec_zero_eq_circSkyVec
example := @Pandora.Symmetry.eccSkyVec_half_phase_not_invariant
example := @Pandora.Symmetry.doubleCover_integral_eq
example := @Pandora.Symmetry.doubleCover_fold_expectation_eq
example := @Pandora.Symmetry.circSkyVec_edgeOn_neg

-- Track 4: Forward-model culling, binary-search window, eclipse bound & sparse chi^2
example := @Pandora.Forward.circSkyVec_norm_sq
example := @Pandora.Forward.circSkyVec_norm_sq_le_one
example := @Pandora.Forward.circSkyVec_norm_sq_ge_cos_sq
example := @Pandora.Forward.eccSkyVec_norm_sq
example := @Pandora.Forward.eccSkyVec_norm_sq_le_one_add_sq
example := @Pandora.Forward.eccSkyVec_norm_sq_ge_one_sub_sq_cos_sq
example := @Pandora.Forward.cullReach_planet_out_of_transit
example := @Pandora.Forward.cullReach_moon_out_of_transit
example := @Pandora.Forward.cullReach_planet_out_of_transit_circ
example := @Pandora.Forward.cullReach_moon_out_of_transit_circ
example := @Pandora.Forward.cullReach_planet_out_of_transit_ecc
example := @Pandora.Forward.cullReach_moon_out_of_transit_ecc
example := @Pandora.Forward.binary_search_window_iff
example := @Pandora.Forward.eclipse_impossible_circular_sound
example := @Pandora.Forward.eclipse_impossible_eccentric_sound
example := @Pandora.Forward.chi2_term_deficit
example := @Pandora.Forward.sparse_chi2_eq
example := @Pandora.Forward.sparse_loglike_eq

-- Track 5: Sampler helpers & overlap lens centroid
example := @Pandora.Sampling.kippingLD_mem_physical_triangle
example := @Pandora.Sampling.kippingLDInv_kippingLD
example := @Pandora.Sampling.kippingLD_kippingLDInv
example := @Pandora.Sampling.kippingLD_jacobian_det
example := @Pandora.Sampling.htProb_pos
example := @Pandora.Sampling.ht_single_unbiased
example := @Pandora.Sampling.ht_expectation_unbiased
example := @Pandora.Sampling.ht_large_weight
example := @Pandora.Sampling.radical_line_half_chord_eq
example := @Pandora.Sampling.lens_centroid_eq

end Pandora.Theorems
