# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

from pathlib import Path

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "derivatives_pricing"
copyright = "2025-2026, Paul Znidaric"
author = "Paul Znidaric"

version = "0.1"
release = "0.1"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "myst_parser",
]

autodoc_member_order = "bysource"
autodoc_typehints = "description"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

language = "en"

# -- Private design notes ----------------------------------------------------
# The superpowers specs and plans live in docs/superpowers/, which is gitignored: they appear in
# local builds only. Sphinx reads documents from this folder alone, so link them in when present,
# and add a "Design notes" section to the index page. Without them (CI, a fresh clone) the index
# page is built exactly as written.

_notes = Path(__file__).resolve().parent.parent / "superpowers"
_link = Path(__file__).resolve().parent / "superpowers"
_has_notes = _notes.is_dir()
if _has_notes and not _link.exists():
    _link.symlink_to(_notes, target_is_directory=True)

_NOTES_TOCTREE = """

.. toctree::
   :maxdepth: 1
   :caption: Design notes
   :glob:

   superpowers/specs/*
   superpowers/plans/*
"""


def _add_notes_toctree(app, docname, source):
    if docname == "index":
        source[0] += _NOTES_TOCTREE


def setup(app):
    if _has_notes:
        app.connect("source-read", _add_notes_toctree)


myst_heading_anchors = 3

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "furo"
html_title = "Derivatives Pricing"
