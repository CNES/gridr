# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# build the matplotlib font cache before the notebooks run to avoid
# matplotlib logging message
import matplotlib.font_manager  # noqa: F401
from sphinx.util import logging

logger = logging.getLogger(__name__)

project = "GridR"
copyright = "2026, Cnes"
author = "CNES"
release = "0.9.0.dev0"
contact_email = "gridr-cnes@cnes.fr"

rst_prolog = """
.. |contact_email| replace:: gridr-cnes@cnes.fr
"""

sphinx_source_path = os.path.dirname(
    os.path.abspath(inspect.getfile(inspect.currentframe()))
)
print(sphinx_source_path)


# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

sys.path.insert(0, os.path.abspath("../../python"))


extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",  # Pour les docstrings Google/NumPy
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx_autodoc_typehints",
    "sphinxcontrib.bibtex",
    # "sphinxcontrib.apidoc",
    # "sphinxcontrib.rustdoc",  # Pour la doc Rust
]

myst_enable_extensions = [
    "dollarmath",  # Enable $...$ et $$...$$ for math
    "amsmath",  # Support advanced math environment
]

# Optionnel : configuration supplémentaire pour MyST
myst_dmath_double_inline = True  # Enable inline $$...$$

mathjax_path = "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"
# mathjax_path = 'https://cdn.jsdelivr.net/npm/mathjax@2/MathJax.js?config=TeX-AMS-MML_HTMLorMML'

mathjax3_config = {
    "tex": {
        "inlineMath": [["$", "$"], ["\\(", "\\)"]],
        "displayMath": [["$$", "$$"], ["\\[", "\\]"]],
    }
}

# BibTeX file(s)
bibtex_bibfiles = ["references.bib"]
# Citation style (optional)
bibtex_default_style = "plain"  # or 'alpha', 'unsrt', etc.

napoleon_google_docstring = True
napoleon_numpy_docstring = True

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

templates_path = ["_templates"]
exclude_patterns = [
    "**/.ipynb_checkpoints",
    "**/.ipynb_checkpoints/*",
]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_rtd_theme"  # Use read the doc theme
html_theme_options = {
    "canonical_url": "",
    "logo_only": False,
    "prev_next_buttons_location": "bottom",
    "style_external_links": True,
    "vcs_pageview_mode": "blob",
    "style_nav_header_background": "#2980B9",  # Header color
}

html_static_path = ["_static"]
html_css_files = [
    "css/style.css",
]

# Automatic generation of api_python
# apidoc_module_dir = "../../python"
# apidoc_output_dir = "source/api_python"
# apidoc_excluded_paths = []
# apidoc_separate_modules = True

# Notebooks management
# -------------------------------------------------------------------------------
notebooks_in_path = os.path.join(sphinx_source_path, "..", "..", "notebooks")
notebooks_out_path = os.path.join(sphinx_source_path, "_notebooks", "generated")
nbconvert_config_path = os.path.join(sphinx_source_path, "nbconvert_config.py")

with open(Path(sphinx_source_path) / "notebooks_list.json") as fp:
    notebooks_list = json.load(fp)
notebooks = [
    {
        "source": f"{notebooks_in_path}/{nb}",
        "md_output": f"{notebooks_out_path}/{nb.replace('.ipynb', '.md')}",
        "img_dir": f"{notebooks_out_path}/{nb.replace('.ipynb', '_files')}",
    }
    for nb in notebooks_list
]


def run_notebook_builds():
    for nb in notebooks:
        try:
            os.makedirs(os.path.dirname(nb["md_output"]), exist_ok=True)
            os.makedirs(nb["img_dir"], exist_ok=True)
            env = os.environ.copy()
            env["DOC_BUILD"] = "1"
            env["DOC_BUILD_FILES_OUTPUT_DIR_PATH"] = nb["img_dir"]
            env["DOC_BUILD_NOTEBOOK_OUTPUT_PATH"] = nb["md_output"]
            subprocess.run(
                [
                    "jupyter",
                    "nbconvert",
                    "--to",
                    "markdown",
                    "--execute",
                    nb["source"],
                    "--output",
                    nb["md_output"],
                    "--config",
                    nbconvert_config_path,
                    "--ExecutePreprocessor.kernel_name=python3",
                ],
                check=True,
                env=env,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as e:
            print("stdout:\n", e.stdout)
            print("stderr:\n", e.stderr)
            raise


def copy_notebook_images(app, exception):
    if exception is None:
        for nb in notebooks:
            src = nb["img_dir"]
            dst = Path(app.outdir) / "_notebooks" / "generated" / Path(src).name

            try:
                shutil.copytree(src, str(dst), dirs_exist_ok=True)
                logger.info("Copied notebook images to build folder.")
            except Exception as e:
                logger.warning(f"Could not copy notebook images: {e}")


# Figures management
# -------------------------------------------------------------------------------
# The figures of some pages are produced by the scripts listed in
# figures_list.json (see docs/scripts/build_figures.py). They are committed and
# regenerated only on request, with the configuration value gridr_build_figures
# (sphinx-build -D gridr_build_figures=stale) or, when it is not set, with the
# environment variable GRIDR_DOC_BUILD_FIGURES:
#   check (default, or 0): nothing is run, out of date figures are reported;
#   stale: only the missing or out of date figures are regenerated;
#   all (or 1): every figure script is run in full.
figures_tool_path = Path(sphinx_source_path).parent / "scripts" / "build_figures.py"


def run_figure_builds(app):
    if not figures_tool_path.is_file():
        logger.warning(f"[figures] {figures_tool_path} not found: figures not checked.")
        return
    spec = importlib.util.spec_from_file_location(
        "gridr_doc_build_figures", figures_tool_path
    )
    build_figures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_figures)

    mode = build_figures.resolve_mode(
        app.config.gridr_build_figures, os.environ.get("GRIDR_DOC_BUILD_FIGURES")
    )
    build_figures.build(
        mode,
        figures_list=Path(sphinx_source_path) / "figures_list.json",
        log=logger.info,
        warn=logger.warning,
    )


def setup(app):
    app.add_config_value("gridr_build_figures", "", "", types=[str, bool])
    app.connect("builder-inited", run_figure_builds)
    app.connect("builder-inited", lambda app: run_notebook_builds())
    app.connect("build-finished", copy_notebook_images)
