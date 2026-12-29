Python Interface
================

This describes the Python interface of Pandora. There are actually two ways to obtain a model: A class-based and a function-based approach.

- The class-based version is more "pythonic" and in line with what users know from packages like `batman <https://github.com/lkreidberg/batman>`_, `Wotan <https://github.com/hippke/Wotan>`_, `TLS <https://github.com/hippke/TLS>`_, and others. It offers various gimmicks such as video animations of transits.
- The function-based version is simpler, procedural, but "ugly" due to passing along many parameters. Depending on the size of the model, it can be a few times faster due to the lack of class instantiation. Its main use case is for model evaluation with MCMC and nested samplers. 

Both versions must yield perfectly identical results. If you find any differences, please open a `bug ticket <https://github.com/hippke/Pandora/issues>`_ on Github.


Define data for a model
-----------------------

.. class:: model_params()

Star parameters:

:R_star: *(float)* Stellar radius [m]
:u1: *(float)* Quadratic limb-darkening [0..1]. Can be a free parameter.
:u2: *(float)* Quadratic limb-darkening [0..1]. Can be a free parameter.

Barycenter parameters:

:per_bary: *(float)* Period of planet-moon barycenter. Unit: [days]. Should be a free parameter when fitting.
:a_bary: *(float)* Semimajor axis of planet-moon barycenter. Unit: [stellar radii, :math:`R_{\star}`]. Should be a free parameter when fitting.
:r_planet: *(float)* Planet radius. Unit: [stellar radii, :math:`R_{\star}`]. Should be a free parameter when fitting.
:b_bary: *(float)* Impact parameter of planet-moon barycenter [0..2]. Should be a free parameter when fitting.
:ecc_bary: *(float)* Eccentricity of barycenter [0..1). Optional, default `0`.
:w_bary: *(float*) Argument of periapsis of barycenter [deg].  Optional, default `0`.
:t0_bary: *(float)* Time of inferior conjunction of planet-moon barycenter [days]. Should NOT be a free parameter when fitting.
:t0_bary_offset: *(float)* Time difference to inferior conjunction of planet-moon barycenter [days]. Should be a free parameter when fitting.
:M_planet: *(float)* Planetary mass [kg]. Should be a free parameter when fitting.

Moon parameters:

:r_moon: *(float)*  Radius. Unit: [stellar radii, :math:`R_{\star}`]. Should be a free parameter.
:per_moon: *(float)*  Orbital period of the moon around the planet [days]. Should be a free parameter.
:tau_moon: *(float)*  Time of periapsis passage [0..1] normalized by period. Should be a free parameter.
:Omega_moon: *(float)* Longitude of the ascending node [0..360 deg]. Should be a free parameter.
:i_moon: *(float)* Orbit inclination [0..360 deg]. Should be a free parameter.
:ecc_moon: *(float)* [0..1) Moon eccentricity. Optional, default `0`.
:w_moon: (*float*) [0..360 deg] Argument of periapsis of the moon orbit. Optional, default `0`.
:M_moon: *(float)* Mass [kg]. Should be a free parameter when fitting.

Other model parameters:

:epoch_distance: (*float*) Time distance between each epoch [days]. Should NOT be a free parameter.
:supersampling_factor: (*int*) (Optional parameter, default value: 1, which represents no supersampling). Higher values are integer multiples for higher supersampling. This compensates for morphological deformation at the cost of computational expense.
:occult_small_threshold: (*float*) (Optional parameter, default value: 0) If the moon radius ``r_moon`` (in stellar radii) is smaller than this value, its occultation is approximated with constant limb darkening under its area (small-body approximation; about 4 ppm error at 0.01, 105 ppm at 0.035, 1300 ppm at 0.1). The default 0 always uses the exact Mandel-Agol model, which is fast enough for sampling. Set a positive value only to trade accuracy for a few percent of speed.
:hill_sphere_threshold: (*float*) (Optional parameter, default value: 1.0) If the moon semimajor axis is larger than *hill_sphere_threshold* times the planet's Hill radius, the moon is considered unphysical. Then, a planet-only model is returned. To keep unphysical systems, set a high value, e.g. *hill_sphere_threshold=100*. (Until 2026-10 the default was 1.1.)
:eclipse_method: Mutual planet-moon eclipses while a body is on the stellar limb use the exact three-circle overlap of star, planet and moon; eclipses with both bodies fully on (or off) the stellar disk use the exact two-circle overlap. (The legacy pixel raster, ``eclipse_method="pixelmap"`` with ``numerical_grid``, was removed in 2026-10; ``numerical_grid`` is no longer an argument of the model functions.)

Time grid:

:epochs: (*int*) Number of transit epochs in time series.
:epoch_duration: (*float*) Duration of each epoch, centered at planetary transit [days]
:cadences_per_day: (*int*) Number of exposures (cadences) per day. Should be constant.


.. note::

   There are 4 values related to planetary period: `t0_bary`, `t0_bary_offset`, `epoch_distance`, and `per_bary`.
   `epoch_distance` is the true planetary period, which you may (or may not) know. If you use Pandora's `time.grid` to generate time stamps, this parameter is used as the planetary period. For sampling, the parameter should be used from your prior information, in combination with `epoch_duration`, so that the time segments are wide enough to contain all relevant transit data.
   For sampling, `t0_bary` is the fixed single point prior information. The uncertainty and free parameter for fitting is given as `t0_bary_offset`. Similarly, `per_bary` is the free period parameter for sampling.
   
   


Example:

::

   import pandoramoon as pandora
   params = pandora.model_params()
   R_sun = 696342000.0           # [m]
   params.R_star = 1 * R_sun     # [m]
   params.u1 = 0.4089            # [0..1]
   params.u2 = 0.2556            # [0..1]

   # Planet parameters
   params.per_bary = 365.25      # [days]
   params.a_bary = 215           # [R_star]
   params.r_planet = 0.1         # [R_star]
   params.b_bary = 0.3           # [0..1]
   params.t0_bary = 11           # [days]
   params.t0_bary_offset = 0     # [days]
   params.M_planet = 1.8986e+27  # [kg]
   params.w_bary = 20            # [deg]
   params.ecc_bary = 0.2         # [0..1)

   # Moon parameters
   params.r_moon = 0.03526       # [R_star]
   params.per_moon = 0.3         # [days]
   params.tau_moon = 0.07        # [0..1]
   params.Omega_moon = 0         # [0..360]
   params.i_moon = 80            # [0..360]
   params.ecc_moon = 0.1         # [0..1)
   params.w_moon = 20            # [deg]
   params.M_moon = 0.05395 * params.M_planet  # [kg]

   # Other model parameters
   params.epochs = 3  # [int]
   params.epoch_duration = 0.6  # 5     # [days]
   params.cadences_per_day = 250        # [int]
   params.epoch_distance = 365.26       # [days]
   params.supersampling_factor = 1      # [int]
   params.occult_small_threshold = 0    # 0: exact
   params.hill_sphere_threshold = 1.2




Get time grid
-------------

For a model comparison, the time series from the real data should be used. For a pure model, Pandora can create a suitable time grid:

.. class:: time(params)

.. method:: time.grid()

Parameters: None (``time(params)`` uses ``t0_bary``, ``epochs``, ``epoch_duration``, ``cadences_per_day``, ``epoch_distance`` and ``supersampling_factor`` from the parameters)

Returns:

:time: (*array*) Timestamps of the model

Example:

::

   time = pandora.time(params).grid()



Evaluate model and obtain lightcurve
------------------------------------

.. class:: moon_model(params)

.. method:: model.light_curve(time)

Parameters:

:time: (*array*) Timestamps at which to evaluate the model, e.g. the time stamps of the data or from ``time.grid()``

Returns:

:flux_total: (*array*) Lightcurve of planet and moon model
:flux_planet: (*array*) Only contributions by the planet
:flux_moon: (*array*)  Only contributions by the moon

Example:

::

   model = pandora.moon_model(params)
   flux_total, flux_planet, flux_moon = model.light_curve(time)


Evaluate model and obtain positions
-----------------------------------

.. method:: model.coordinates(time)

Parameters:

:time: (*array*) Timestamps at which to evaluate the model

Returns: sky-plane positions in stellar radii, with the star at the origin. With ``supersampling_factor > 1``, one value per supersampled time stamp.

:px: (*array*) Planet X position at each timestamp
:py: (*array*)  Planet Y position at each timestamp
:mx: (*array*) Moon X position at each timestamp
:my: (*array*) Moon Y position at each timestamp

Example:

::

   model = pandora.moon_model(params)
   px_bary, py_bary, mx_bary, my_bary = model.coordinates(time)


Evaluate model and obtain transit video
---------------------------------------

.. method:: model.video(time, limb_darkening=True, teff=6000, planet_color="black", moon_color="black", ld_circles=100)

Requires matplotlib and tqdm (``pip install pandoramoon[plots]``).

Parameters:

:time: (*array*) Timestamps at which to evaluate the model, one video frame per timestamp (per supersampled timestamp if ``supersampling_factor > 1``)
:limb_darkening: (*boolean*) If `True` (default), a limb-darkened star is painted using the model parameters u1, u2. If `False`, a uniformly yellow star is painted.
:teff: (*float*) Star temperature in [2300..12000] K to draw the star color according to "Digital color codes of stars" (`Harre & Heller 2021 <https://arxiv.org/pdf/2101.06254.pdf>`_). Default: `6000`.
:planet_color: (*string*) A matplotlib color for the planet. Default: "black".
:moon_color: (*string*) A matplotlib color for the moon. Default: "black".
:ld_circles: (*int*) Number of concentric circles used to paint the limb-darkened star. Default: `100`.

Returns: Matplotlib FuncAnimation object which can be viewed or saved to disk.

Example:

::

   model = pandora.moon_model(params)
   video = model.video(
       time=time,
       limb_darkening=True,
       teff=3000, 
       planet_color="black",
       moon_color="black",
       ld_circles=200
   )
   video.save(filename="video.mp4", fps=10, dpi=200)


.. note::

   Creation takes considerable time. A progress bar is shown during video creation.
   
   
.. note::

   Sizes of planet and moon may not be pixel-perfect due to scaling done by Matplotlib.
   


Convert quadratic limb darkening priors
---------------------------------------

.. function:: helpers.ld_convert

To sample the quadratic limb darkening coefficients more efficiently, Pandora offers a conversion routine to calculate :math:`u_1=2\sqrt{q_1}q_2` and :math:`u_2=\sqrt{q_1}(1-2q_2)` based on :math:`q_1` and :math:`q_2` from the unit hypercube. This procedure has been shown to reduce the prior volume `Kipping (2013) <https://ui.adsabs.harvard.edu/abs/2013MNRAS.435.2152K/abstract>`_.

Parameters: 

:q1: :q2: (*float*): Priors [0..1] as provided by the sampler's unit hypercube

Returns:

:u1: :u2: (*float*) Limb darkening parameter u1, u2 for quadratic limb darkening calculation

Example:

::

   from pandoramoon.helpers import ld_convert
   u1, u2 = ld_convert(q1=0.4, q2=0.6)

The inverse is also provided, e.g. for verification:

.. function:: helpers.ld_invert

Parameters: 

:u1: :u2: (*float*) Limb darkening parameter u1, u2 for quadratic limb darkening calculation

Returns:

:q1: :q2: (*float*): Limb darkening parameter as defined by `Kipping (2013) <https://ui.adsabs.harvard.edu/abs/2013MNRAS.435.2152K/abstract>`_,

Example:

::

   from pandoramoon.helpers import ld_invert
   q1, q2 = ld_invert(u1=0.5, u2=0.5)


.. _configuration:

Configuration
-------------

Two files in the package directory hold the values that are not function arguments:

:physics.cfg: physical constants (G, day, R_sun, M_sun, M_jup), available as ``pandoramoon.constants``.
:settings.cfg: default settings and tuning values, each with its source: ``[model]`` (defaults of ``hill_sphere_threshold`` and ``occult_small_threshold``), ``[supersampling]`` (``NestedSampler(supersampling="auto")``), ``[fit]`` (accuracy presets, run and step limits), ``[fit_rules]`` (the decision rules of the fit, ``pandoramoon.nss.FIT_RULES``), ``[detect]`` (recall presets, threshold and jackknife cut of ``detect``), ``[prepare]`` (defaults of ``prepare_lightcurve``) and ``[priors]`` (factors of ``default_priors``).

Both are read once at import (``pandoramoon._config.settings()`` returns the parsed settings). Arguments passed to a function override the file's defaults. Changing the files changes calibrated behaviour (detection threshold, fit accuracy); prefer function arguments.

Numerical code is compiled by numba on first use and cached. Pandora hashes its source, configuration and table files at import and clears its numba cache once when any of them changed, so edits to the ``.cfg`` files take effect (one recompilation).

Environment variables:

:PANDORA_QUIET: ``1`` silences the compile notice on stderr.
:PANDORA_BUILDING_TABLES: ``1`` only while regenerating the limb-darkening tables (``occult.py``); otherwise a missing table raises an error.
