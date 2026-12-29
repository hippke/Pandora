Installation
============

Install with ``pip install pandoramoon``. Optional extras:

- videos and plots: ``pip install "pandoramoon[plots]"``
- light-curve preparation with wotan: ``pip install "pandoramoon[search]"``
- GPU sampler (NVIDIA, experimental): ``pip install "pandoramoon[gpu]"``, which brings the CUDA 13 runtime as pip wheels; for drivers older than CUDA 13 add ``pip install "numba-cuda[cu12]"``

Compatibility has been tested for Python 3.14:

::

   conda create -n pandora_env python=3.14
   conda activate pandora_env
   pip install pandoramoon

To test, run:

::

   git clone https://github.com/hippke/Pandora/
   cd Pandora/examples
   python example.py

This should show a Matplotlib figure and produce a video within a minute.

The first use after installation or an update compiles Pandora's numerical code (up to a few minutes, with a one-line notice on stderr; ``PANDORA_QUIET=1`` silences it). Later runs load the cached result. Default settings and tuning values are in ``pandoramoon/settings.cfg``, physical constants in ``pandoramoon/physics.cfg``; see :ref:`configuration`.

For sampling with external samplers, the following packages are useful:

::

   pip install scipy cython
   pip install ultranest dynesty h5py
