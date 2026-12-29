# Sphinx configuration for https://pandora-moon.readthedocs.io
# The docs are hand-written reStructuredText; the package is not imported (no numba needed to build them).
import os

_here = os.path.dirname(os.path.abspath(__file__))
_version = {}
with open(os.path.join(_here, "..", "pandoramoon", "version.py")) as f:
    exec(f.read(), _version)

project = "Pandora"
author = "Michael Hippke & René Heller"
copyright = "2021-2026, Michael Hippke & René Heller"
version = release = _version["PANDORA_VERSIONING"]

root_doc = "index"
extensions = ["sphinx.ext.mathjax"]
exclude_patterns = ["_build", "requirements.txt"]

html_theme = "sphinx_rtd_theme"
html_logo = "source/logo.png"
html_title = f"Pandora {release}"
