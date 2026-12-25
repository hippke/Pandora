![Logo](https://github.com/hippke/pandora-dev/blob/main/docs/source/logo_v8_fav.png?raw=true)
## Fast open-source exomoon transit detection algorithm

[![pip](https://img.shields.io/badge/pip-install%20pandoramoon-blue.svg)](https://pypi.org/project/pandoramoon/)
[![Documentation](https://img.shields.io/badge/Documentation-%E2%9C%93-blue.svg)](https://pandora-moon.readthedocs.io/en/latest/index.html)
[![Image](https://img.shields.io/badge/Examples-%E2%9C%93-blue.svg)](https://github.com/hippke/Pandora/tree/main/examples)
[![Image](https://img.shields.io/badge/arXiv-2205.09410-blue.svg)](https://arxiv.org/abs/2205.09410)
[![Image](https://img.shields.io/badge/arXiv-2612.24953-blue.svg)](https://arxiv.org/abs/2612.24953)
[![Image](https://img.shields.io/badge/arXiv-2611.31456-blue.svg)](https://arxiv.org/abs/2611.31456)
[![Lean 4](https://img.shields.io/badge/Lean%204-86%20theorems%20verified-brightgreen.svg)](https://github.com/hippke/Pandora/tree/main/lean)

> Named after the imaginary 5th moon of the gas giant Polyphemus, orbiting Alpha Centauri A, in the film [Avatar](https://james-camerons-avatar.fandom.com/wiki/Pandora). 

Pandora employs an analytical photodynamical model, including:
- Stellar limb darkening
- Full and partial planet-moon eclipses (exact analytic three-circle overlap, also on the stellar limb)
- Barycentric motion of planet and moon

To search for moons, Pandora includes a nested sampler (`NestedSampler`, see "Fitting" below) that fits planet+moon and planet-only models and returns their Bayesian evidences. Two tutorials show the workflow: [detection](https://github.com/hippke/Pandora/blob/main/examples/tutorial_detection.ipynb) and [characterisation](https://github.com/hippke/Pandora/blob/main/examples/tutorial_characterisation.ipynb) (a planet+moon injection into a light curve with stellar variability and red noise, detrending, the fast detection test, the full fit, corner plots and the Bayes factor). Pandora is fast: on the example data (3 transits at 30-min cadence) one likelihood evaluation takes about 3-4 microseconds on one core, and the complete planet+moon retrieval takes a few minutes on a 16-core machine. Through the `Likelihood` object, Pandora can also be used with other samplers, e.g. [UltraNest](https://github.com/JohannesBuchner/UltraNest) or [dynesty](https://github.com/joshspeagle/dynesty).


### Create transit light curve

The following Python code snippet illustrates how to work with Pandora. To keep it short, it omits the long list of required parameters. A complete and working example can be found [to create a Figure](https://github.com/hippke/Pandora/blob/main/examples/example_figure.py) and a [video](https://github.com/hippke/Pandora/blob/main/examples/example_video.py).
```
import pandoramoon as pandora
params = pandora.model_params()
params.per_bary = 365.25  # [days]
# (...) See tutorials for list of parameters
time = pandora.time(params).grid()
model = pandora.moon_model(params)
flux_total, flux_planet, flux_moon = model.light_curve(time)

plt.plot(time, flux_planet, color="blue")
plt.plot(time, flux_moon, color="red")
plt.plot(time, flux_total, color="black")
plt.show()
```
![lc](https://github.com/hippke/Pandora/blob/main/docs/source/lc_image.png?raw=true)

### Create video
With Pandora, you can create transit videos to understand, teach, and explore exomoon transits. Try it out:

```
video = model.video(
    time=time,
    limb_darkening=True, 
    teff=3200,
    planet_color="black",
    moon_color="black",
    ld_circles=100
)
video.save(filename="video.mp4", fps=25, dpi=200)
```
Videos approximate the true light curve as calculated by Pandora very well. They are, however, not pixel-perfect due to the underlying Matplotlib render engine. Klick the image to view the video:

[![Video](https://github.com/hippke/Pandora/blob/main/docs/source/Screenshot%202022-05-19%20at%2023.39.03.png?raw=true)](https://youtu.be/89lEuPgrl8s)

### Log-likelihood for samplers
For fits (e.g. with UltraNest), use the `Likelihood` object. It precomputes the data terms once, evaluates the model only for samples near transit, and allocates no full-length arrays per call (one call on a 3-year, 1-minute-cadence light curve takes ~0.25 ms on one laptop core). It returns `-0.5 * nansum(((flux_total - data) / yerr)**2)`; NaN data get weight 0:

```
like = pandora.Likelihood(time, data, yerr, epoch_distance=params.epoch_distance,
                          supersampling_factor=1, occult_small_threshold=0,
                          hill_sphere_threshold=1.0)
logL = like(u1, u2, R_star, per_bary, a_bary, r_planet, b_bary, w_bary, ecc_bary,
            t0_bary, t0_bary_offset, M_planet, r_moon, per_moon, tau_moon,
            Omega_moon, i_moon, ecc_moon, w_moon, M_moon)
```
See the [characterisation tutorial](https://github.com/hippke/Pandora/blob/main/examples/tutorial_characterisation.ipynb). The model functions take the same arguments as `pandora()`:

| Function | Returns | Use |
|---|---|---|
| `pandora()` | fluxes (planet, moon, total) and planet/moon coordinates, float64 | `video()`, `coordinates()`, everything |
| `pandora_flux()` | the three fluxes, float64 | plots, `light_curve()`-like use |
| `pandora_deficit()` | `1 - flux` for the three components, float32 (half the memory; 2^-24 relative precision of the deficit) | own likelihoods on dense arrays |
| `pandora_window()` | `(idx, flux_planet, flux_moon, flux_total)` at the output cadences near transit only (flux is 1 elsewhere); `time_sorted=True` for ascending time | own likelihoods, sparse |

### Searching for moons: detection and characterisation
Two tutorials (synthetic data with stellar variability and red noise, detrending with wotan, injection and retrieval) show the whole workflow for first-time users: [detection](https://github.com/hippke/Pandora/blob/main/examples/tutorial_detection.ipynb) (a fast test, seconds per light curve) and [characterisation](https://github.com/hippke/Pandora/blob/main/examples/tutorial_characterisation.ipynb) (the full fit). Six [blind retrievals](https://github.com/hippke/Pandora/tree/main/examples/blind_retrievals) of PLATO-like light curves show the analysis of data with unknown content, from data checks to Bayes factors, injection-retrieval sensitivity maps and an assessment of the evidence.

```
priors = pandora.default_priors(t0_bary=t0, per_bary=P, r_planet=0.1)        # calibrated moon priors; planet mass from the radius unless given
lc = pandora.prepare_lightcurve(time, flux, t0=t0, period=P, duration=T14, priors=priors)   # wotan biweight, mask 1.0 / window 4.0 T14; fit windows cover the moon's reach; errors sigma(t) x beta
like = pandora.Likelihood(lc["time"], lc["flux"], lc["flux_err"], epoch_distance=P)
det = pandora.detect(like, priors)              # dlnz, candidate (dlnz > 3 and the moon seen in >= 2 transits)
results = pandora.NestedSampler(like, priors).run()    # full fit; 30-min data are supersampled automatically
```

### On an NVIDIA GPU, and with simultaneous GP detrending
`NestedSampler(..., device="gpu")` runs the planet+moon fit on an NVIDIA GPU (`pip install "pandoramoon[gpu]"`, which brings the CUDA 13 runtime as pip wheels; for drivers older than CUDA 13 add `pip install "numba-cuda[cu12]"`; FP32 kernels, validated against the FP64 CPU model). On a consumer RTX 5060 the [GPU tutorial](https://github.com/hippke/Pandora/blob/main/examples/tutorial_characterisation_gpu.ipynb) fit takes 36 s instead of 164 s on all 32 threads of a Ryzen 9 7950X; on real Kepler light curves the likelihood is 6-10x faster than on that CPU. Scope: circular planet orbits, moon eccentricity <= 0.9.

`Likelihood(time, flux, flux_err, ..., gp=GP(amp, tau, err_scale))` fits the raw light curve as transit model + Gaussian process + white noise instead of detrending it first (**experimental**). The GP is an SHO kernel with fixed hyperparameters (estimate them with `GP.fit` on the data outside the transits), computed exactly by a Kalman filter on the CPU and the GPU; the planet-only model uses the same GP. The [GP tutorial](https://github.com/hippke/Pandora/blob/main/examples/tutorial_characterisation_GP.ipynb) shows a case where a masked biweight filter produces a false moon and the GP does not.

With the hyperparameters fixed, the Bayes factor of a *real* moon is too high: a planet-only model with a free GP explains part of the moon's dips as stellar variability (test case: ΔlnZ 1406 with fixed hyperparameters, ~347 marginalised over them; without a moon both agree to 0.1). `NestedSampler(..., gp_profile=True)` refits the hyperparameters for each model (seconds to a minute) and reports `results["dlogz_conservative"]`: quote that one. The GP's cost does not grow with the data around the transits (gaps longer than the GP's decay time are skipped), so give `GP.fit` and the fit ±3 d around each transit or the whole light curve. Speed on Kepler-747 b (Ryzen 9 7950X, 32 threads / RTX 5060): white noise 0.66 / 5.8 M likelihood calls per second, GP 0.51 / 3.2.

```
from pandoramoon.gp import GP
gp = GP.fit(time, flux, flux_err, mask=in_transit_and_moon_reach)     # hyperparameters, milliseconds
like = pandora.Likelihood(time, flux, flux_err, epoch_distance=P, gp=gp)   # raw (normalised) flux, not detrended
results = pandora.NestedSampler(like, priors, device="gpu", gp_profile=True).run()   # or device="cpu"
print(results["dlogz"], results["dlogz_conservative"])   # quote the conservative Bayes factor
```

Options for real light curves (all on the CPU and the GPU): `GP.fit(..., kernel="sho_q" | "sho2" | "rotation")` for an SHO term with a fitted quality factor, two terms (slow trend + granulation), or a rotation kernel (celerite2's `RotationTerm` + granulation; needs data covering several rotations); `baseline="offset"` or `"linear"` with `gap=0.5` for a marginalised baseline per segment (Kepler quarters, or data windows around each transit), with the GP independent across gaps; `clip=True` flags flares (also inside the transit windows) and outliers, returned as `gp.outliers` (set those fluxes to NaN). Terms can also be combined by hand: `GP(terms=[SHO(amp, tau, Q), Rotation(amp, period)], baseline="offset", gap=0.5)`.

### Fitting: evidence and posterior with the built-in nested sampler
`NestedSampler` fits a `Likelihood` with priors, compares planet+moon with planet-only (Bayes factor) and checks its own convergence. Parameters are Pandora's (same names and units); give a prior or a fixed number for each. The limb darkening is set as `q1, q2` (Kipping) or `u1, u2` (e.g. `Normal` priors from stellar models, with `ld_correlation`). `w_bary`, `ecc_bary`, `ecc_moon` and `w_moon` default to 0.

```
from pandoramoon import NestedSampler, Uniform, LogUniform, Normal
R_sun = 696_342_000
priors = dict(q1=Uniform(0, 1), q2=Uniform(0, 1), R_star=Uniform(0.4 * R_sun, 1.2 * R_sun),
              per_bary=Uniform(360.25, 370.25), a_bary=Uniform(210, 220), r_planet=Uniform(0.07, 0.11),
              b_bary=Uniform(0, 1), t0_bary=11.0, t0_bary_offset=Uniform(-0.05, 0.05),
              M_planet=Uniform(1.5e27, 2.5e27), r_moon=Uniform(0.01, 0.07), per_moon=Uniform(0, 50),
              tau_moon=Uniform(0, 1), Omega_moon=Uniform(0, 180), i_moon=Uniform(0, 180), M_moon=Uniform(1, 1e27))
sampler = NestedSampler(like, priors, log_dir="fit_out")    # model="moon" (default) or "planet"
results = sampler.run()                                     # accuracy="medium" (logZ +-0.2, default) or "high"
sampler.print_results()
results["logz"], results["logzerr"], results["dlogz"]      # dlogz = logZ(moon) - logZ(planet only)
results["samples"], results["paramnames"]                  # equal-weight posterior samples
results["planet"]                                           # the planet-only fit, same structure
```
- **Results** follow UltraNest's result dictionary: `logz`, `logzerr`, `samples`, `weighted_samples`, `posterior` (mean, stdev, median, errlo, errup), `maxlikelihood`, `ncall`, `ess`, `H`, `paramnames`. In addition: `passed` (the self-checks), `history`, `nsteps`, `runs`, `multimodal`, `warnings`, and for moon fits `planet`, `dlogz`, `dlogzerr`, `jackknife` (the moon's fit improvement per transit).
- **Files** (`log_dir`) are laid out as in UltraNest: `info/results.json`, `info/post_summary.csv`, `chains/equal_weighted_post.txt`, `chains/weighted_post.npz`, `plots/corner.pdf` (`sampler.plot_corner()`, needs `corner`). The planet-only fit goes to `log_dir/planet/`. Every finished run is stored, so `resume="resume"` continues an interrupted fit; `"subfolder"` (default) or `"overwrite"` start a new one.
- **Sampler:** `pandoramoon.nss` is a compiled nested slice sampler. It runs independent runs on all cores (`threads=`), merges them and adds runs and longer chains until its error and reproducibility checks pass. The likelihood is compiled once per process (~15 s) and reused for every fit.
- **Moon orbit:** by default the moon's period and phase are sampled as phases at transit, which removes the comb of period aliases. An exact weight keeps your prior, evidence and posterior unchanged. This needs a `per_moon` prior with an upper bound ≤ the planet period and `tau_moon=Uniform(0, 1)`; otherwise the native parameters are sampled (`moon_phase=False` forces this).

### Formal verification (Lean 4)
All core mathematical statements underlying Pandora 2—the vernier coordinate bijection and stroboscopic phase invariance, the Jacobian and exact importance-weighted evidence and posterior preservation (for general period priors, with the excluded short-period add-back), the orbit-count coverage and contact-period lower bound, the circular/eccentric orbital symmetries and node–phase double cover, the forward-model culling, binary-search window, eclipse-impossibility, and sparse-$\chi^2$ soundness bounds, plus the Kipping limb-darkening bijection, Horvitz–Thompson thinning unbiasedness, and overlap lens centroid—are machine-verified in Lean 4 (86 theorems, `0` `sorry`, `0` `native_decide`, standard axioms only, built on Mathlib and [TauCeti](https://github.com/TauCetiProject/TauCeti)). See [lean/README.md](lean/README.md) for build and audit instructions and [lean/docs/traceability.md](lean/docs/traceability.md) for the statement-by-statement map and scope boundaries (floating-point margins and analytic flux accuracy are verified by `tests/`).

### Installation
Install with `pip install pandoramoon` (videos and plots: `pip install pandoramoon[plots]`; light-curve preparation with wotan: `pip install pandoramoon[search]`). Compatibility has been tested for the latest Python 3.14 (January 2026):

```
conda create -n pandora_env python=3.14
conda activate pandora_env
pip install pandoramoon
```

To test, run:
```
git clone https://github.com/hippke/Pandora/
cd Pandora/examples
python example.py
```
This should show a Matplotlib figure and produce a video within a minute.

The first use after installation or an update compiles Pandora's numerical code (up to a few minutes, with a one-line notice on stderr; `PANDORA_QUIET=1` silences it); later runs load the cached result. Default settings and tuning values (model thresholds, sampler accuracy presets and fit rules, detection presets, light-curve preparation, default priors) are in `pandoramoon/settings.cfg`, physical constants in `pandoramoon/physics.cfg`; see [Configuration](docs/Interface.rst#configuration).

For sampling, the following packages will be useful:
```
pip install scipy cython
pip install ultranest dynesty h5py
```



Contributing
----------------
All my repositories embrace collaboration between humans and AI. Contributions are welcome, whether they are written by you, by an AI assistant, or by both together, and they will be handled promptly. Please open an [issue](https://github.com/hippke/pandora/issues) or a pull request.

Attribution
----------------
Please cite [Hippke & Heller (2022, A&A)](https://ui.adsabs.harvard.edu/abs/2022A%26A...662A..37H/abstract) if you find this code useful in your research. The BibTeX entry for the paper is:

```
@ARTICLE{2022A&A...662A..37H,
       author = {{Hippke}, Michael and {Heller}, Ren{\'e}},
        title = "{Pandora: A fast open-source exomoon transit detection algorithm}",
      journal = {\aap},
     keywords = {methods: data analysis, planets and satellites: detection, techniques: photometric},
         year = 2022,
        month = jun,
       volume = {662},
          eid = {A37},
        pages = {A37},
          doi = {10.1051/0004-6361/202243129},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2022A&A...662A..37H},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

If you use Pandora 2 (vernier coordinates, the nested sampler and the fast detection test), please also cite [Hippke & Heller (2026), *Exomoon searches in stellar light curves within seconds using vernier coordinates*](https://arxiv.org/abs/2612.24953). The exact three-circle overlap used for planet-moon eclipses is described in [Hippke & Heller (2026), *An exact and fast solution for the common overlap of three disks in mutual transits and eclipses*](https://arxiv.org/abs/2611.31456):

```
@ARTICLE{2026arXiv261224953H,
       author = {{Hippke}, Michael and {Heller}, Ren{\'e}},
        title = "{Exomoon searches in stellar light curves within seconds using vernier coordinates}",
      journal = {arXiv e-prints},
         year = 2026,
        month = dec,
          eid = {arXiv:2612.24953},
        pages = {arXiv:2612.24953},
archivePrefix = {arXiv},
       eprint = {2612.24953},
 primaryClass = {astro-ph.EP}
}

@ARTICLE{2026arXiv261131456H,
       author = {{Hippke}, Michael and {Heller}, Ren{\'e}},
        title = "{An exact and fast solution for the common overlap of three disks in mutual transits and eclipses}",
      journal = {arXiv e-prints},
         year = 2026,
        month = nov,
          eid = {arXiv:2611.31456},
        pages = {arXiv:2611.31456},
archivePrefix = {arXiv},
       eprint = {2611.31456},
 primaryClass = {astro-ph.EP}
}
```
