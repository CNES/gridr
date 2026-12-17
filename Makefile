# GridR Makefile
# ============================================================================
# EXTERNAL VARIABLES
# ============================================================================ 
# UV_PYTHON : python interpreter used by uv 
# GRIDR_UV_SYNC_ARGS : extra arguments of uv sync
# GRIDR_UV_LOCK_MODE : --locked (default) or --frozen
# Mirror settings, token, certificates belong to uv user config or to the CI
# variables ; they do not belong here !
# GRIDR_SPHINX_BUILD_PATH : set sphinx output path
# GRIDR_DOC_FIGURES_MODE : mode of build-doc-figures (all, stale or check)
# BUILD_DIST_OUTDIR
# COVERAGE_REPORT_TAG
# GRIDR_VENV
# PIP_ARG_MAIN
# RUSTFLAGS : indirectly used by cargo build process
# =============================================================================
# KEY RULES :
#   lib_libgridr.so and _libgridr.so are FILE targets (non-PHONY).
#   Make does not build Rust ONLY IF a source file is newer than .so.
# =============================================================================
ROOT_DIR := $(dir $(realpath $(lastword $(MAKEFILE_LIST))))

.DEFAULT_GOAL := help
SHELL := /bin/bash

export RUSTFLAGS ?= -C target-feature=+avx2,+fma

# Project path to the python directory
GRIDR_PYTHON_PATH := $(ROOT_DIR)python/gridr
# Project path to the rust workspace root (contains gridr and gridr-py)
GRIDR_RUST_WORKSPACE_PATH := $(ROOT_DIR)rust
# Project path to the PyO3 binding crate (the one producing the cdylib);
# cargo auto-detects the workspace root from here, but the actual `target/`
# directory lives at GRIDR_RUST_WORKSPACE_PATH, not under this crate.
GRIDR_RUST_PYAPI_CRATE_PATH := $(ROOT_DIR)rust/gridr-py

# In order to perform tests with pytest we have to build the rust library and to create
# a symbolic link to the target path
GRIDR_LIBGRIDR_SO_BUILD_TARGET := $(GRIDR_RUST_WORKSPACE_PATH)/target/release/lib_libgridr.so
GRIDR_LIBGRIDR_SO_PYTEST_TARGET := $(GRIDR_PYTHON_PATH)/cdylib/_libgridr.so
GRIDR_LIBGRIDR_SO_PYTEST_TARGET_EXT := $(GRIDR_PYTHON_PATH)/cdylib/_libgridr.*.so

GRIDR_LIBGRIDR_DOC_BUILD_PATH := $(GRIDR_RUST_WORKSPACE_PATH)/target/doc

GRIDR_BENCHMARKS_PATH := $(ROOT_DIR)/benchmarks/
GRIDR_RUST_BENCHMARKS_RESULTS_PATH := $(GRIDR_BENCHMARKS_PATH)/results/criterion

GRIDR_DOCS_ROOT_PATH := $(ROOT_DIR)docs
GRIDR_DOC_FIGURES_MODE ?= all

ifdef GRIDR_SPHINX_BUILD_PATH
	GRIDR_SPHINX_DOC_BUILD_PATH = "$(GRIDR_SPHINX_BUILD_PATH)"
else
	GRIDR_SPHINX_DOC_BUILD_PATH = "$(GRIDR_DOCS_ROOT_PATH)/build"
endif

# Scripts path
GRIDR_SCRIPTS_PATH := $(ROOT_DIR)scripts

# Check cargo
CHECK_CARGO = $(shell command -v cargo 2> /dev/null)

UV ?= uv
ifeq (, $(shell command -v $(UV) 2> /dev/null))
    $(error "uv not found in $(PATH)")
endif

# Python requested by the user.
GRIDR_PYTHON_REQUEST := $(UV_PYTHON)
GRIDR_PYTHON := $(shell $(UV) --project $(ROOT_DIR) python find --system $(UV_PYTHON) 2>/dev/null)

# Extra Build configuration (abi3 feature)
BUILD_EXTRA_CONFIG := $(ROOT_DIR)dist_extra_config.cfg

#GLIBC_VERSION := $(shell ldd --version | head -n1 | sed 's/(.*)//' | grep -o '[0-9]*\.[0-9]*')
#MANYLINUX_GLIBC_TAG := manylinux_2_$(shell echo $(GLIBC_VERSION) | cut -d. -f2)

ifndef BUILD_DIST_OUTDIR
	BUILD_DIST_OUTDIR = "dist_$(PYTHON_VERSION_CUR)"
endif

# Tag to use in coverage report basename
ifndef COVERAGE_REPORT_TAG
	COVERAGE_REPORT_TAG = ""
endif

# Python used by uv: the UV_PYTHON request if set, else the default of uv for
# the project. Active virtualenvs are ignored. The path is exported so that uv
# creates the venv with the same Python as the one in its name.
GRIDR_PYTHON := $(shell $(UV) --project $(ROOT_DIR) python find --system $(UV_PYTHON) 2>/dev/null)
GRIDR_PYTHON_VERSION := $(if $(GRIDR_PYTHON),$(shell $(GRIDR_PYTHON) -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null))
ifneq ($(GRIDR_PYTHON),)
	export UV_PYTHON := $(GRIDR_PYTHON)
endif

# Virtualenv directory, created and synced by uv (see the venv target).
# Example: UV_PYTHON=3.15 make venv, or GRIDR_VENV="venv/other-venv/" make venv
GRIDR_VENV_DIR := $(abspath $(or $(GRIDR_VENV),$(ROOT_DIR)venv/venv_py$(GRIDR_PYTHON_VERSION)))
GRIDR_VENV_PYTHON := $(GRIDR_VENV_DIR)/bin/python
GRIDR_VENV_TEST_BUILD := $(GRIDR_VENV_DIR)_test_build

# uv uses GRIDR_VENV_DIR as the project environment
export UV_PROJECT_ENVIRONMENT := $(GRIDR_VENV_DIR)
# PyO3 builds against the python of the virtualenv
export PYO3_PYTHON := $(GRIDR_VENV_PYTHON)

# Run a command in the virtualenv without syncing it
UV_RUN := $(UV) --project $(ROOT_DIR) run --no-sync

# --locked fails if uv.lock is outdated. --frozen uses uv.lock as it is.
GRIDR_UV_LOCK_MODE ?= --locked
GRIDR_UV_SYNC_ARGS ?=

# Collect all Rust source files for dependency tracking.
# This allows Make to rebuild the library only when Rust sources actually change.
# Collect all Rust source files for dependency tracking.
# This allows Make to rebuild the library only when Rust sources actually change.
# Includes the gridr crate since gridr-py depends on it directly.
RUST_SOURCES := $(shell find $(GRIDR_RUST_WORKSPACE_PATH)/gridr-py/src $(GRIDR_RUST_WORKSPACE_PATH)/gridr/src -name '*.rs' 2>/dev/null) \
                $(GRIDR_RUST_WORKSPACE_PATH)/Cargo.toml \
                $(GRIDR_RUST_WORKSPACE_PATH)/Cargo.lock \
                $(GRIDR_RUST_PYAPI_CRATE_PATH)/Cargo.toml \
                $(GRIDR_RUST_WORKSPACE_PATH)/gridr/Cargo.toml

#.PHONY: info
#info:
#	@echo "glibc version: $(GLIBC_VERSION)"
#	@echo "manylinux tag: $(MANYLINUX_GLIBC_TAG)"

################ MAKE targets by sections ######################

.PHONY: help
help: ## this help
	@echo "      GRIDR MAKE HELP"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-30s\033[0m %s\n", $$1, $$2}'| sort

.PHONY: check
check: ## check if cargo is installed
	@[ "$(CHECK_CARGO)" ] || ( echo ">> cargo not found"; exit 1 )

.PHONY: check-python
check-python:
	@if [ -z "$(GRIDR_PYTHON_REQUEST)" ]; then \
		echo "ERROR: set UV_PYTHON, for example UV_PYTHON=3.12 make venv"; exit 1; \
	fi
	@if [ -z "$(GRIDR_PYTHON)" ]; then \
		echo "ERROR: uv found no Python for '$(GRIDR_PYTHON_REQUEST)' (see uv python list)"; exit 1; \
	fi

# Make compares its timestamp against uv.lock and pyproject.toml: if one of them
# is newer, uv syncs the venv again. The project itself is not installed
# (--no-install-project): the tests and the doc use the library built by
# the build-rust target.
GRIDR_VENV_SENTINEL := $(GRIDR_VENV_DIR)/.make_sentinel

.PHONY: venv
venv: $(GRIDR_VENV_SENTINEL) ## create or update the virtualenv

$(GRIDR_VENV_SENTINEL): $(ROOT_DIR)uv.lock $(ROOT_DIR)pyproject.toml | check-python
	@echo "Syncing venv in $(GRIDR_VENV_DIR) with $(GRIDR_PYTHON)"
	@$(UV) --project $(ROOT_DIR) sync $(GRIDR_UV_LOCK_MODE) --no-install-project $(GRIDR_UV_SYNC_ARGS)
	@touch $(GRIDR_VENV_SENTINEL)

# uv.lock must only hold PyPI URLs, in order to make it work on every site.
# Behind a mirror, use a uv proxy index (see the developer guide). A mirror set
# with UV_DEFAULT_INDEX would be written into uv.lock.
.PHONY: lock
lock: ## update uv.lock after a change in pyproject.toml
	@if [ -n "$$UV_DEFAULT_INDEX$$UV_INDEX_URL" ]; then \
		echo "ERROR: unset UV_DEFAULT_INDEX and UV_INDEX_URL before locking"; exit 1; \
	fi
	@$(UV) --project $(ROOT_DIR) lock $(GRIDR_UV_LOCK_ARGS)
	@$(MAKE) --no-print-directory lock-urls

.PHONY: lock-upgrade
lock-upgrade: ## upgrade all the packages of uv.lock to their latest versions
	@$(MAKE) lock GRIDR_UV_LOCK_ARGS=--upgrade

.PHONY: lock-urls
lock-urls: ## check that uv.lock only holds PyPI URLs
	@bad=$$(grep -oE '(registry|url) = "https?://[^/"]*' $(ROOT_DIR)uv.lock | sort -u \
		| grep -v -E 'registry = "https://pypi.org|url = "https://files.pythonhosted.org' || true); \
	if [ -n "$$bad" ]; then \
		echo "ERROR: uv.lock holds URLs other than PyPI:"; echo "$$bad"; exit 1; \
	fi

.PHONY: lock-check
lock-check: lock-urls ## check that uv.lock is up to date and holds PyPI URLs only
	@$(UV) --project $(ROOT_DIR) lock --check


# The compiled .so is the real build artifact. Make tracks it against all Rust
# sources: a rebuild is triggered only when a source file is newer than the .so,
# or when the .so is absent. The symlink for pytest is created here as well,
# so there is a single rule responsible for both the build and the link.
#
# FIX — previously build-rust was .PHONY, which forced a Rust rebuild on every
# invocation of any target that depended on it (e.g. test-python). Removing
# .PHONY and making the .so the target lets Make decide whether work is needed.
$(GRIDR_LIBGRIDR_SO_BUILD_TARGET): $(GRIDR_VENV_SENTINEL) $(RUST_SOURCES) | check
	@echo "Building libgridr.so rust library..."
	@echo "Rust crate location : $(GRIDR_RUST_PYAPI_CRATE_PATH)"
	@echo "INFO: Rust build flags : $(RUSTFLAGS)"
	#@source $(GRIDR_VENV)/bin/activate && cd $(GRIDR_RUST_PYAPI_CRATE_PATH) && cargo build --release
	@cd $(GRIDR_RUST_PYAPI_CRATE_PATH) && cargo build --release

# The pytest symlink depends only on the compiled .so.
# It is recreated whenever the .so is rebuilt (i.e. newer than the symlink).
$(GRIDR_LIBGRIDR_SO_PYTEST_TARGET): $(GRIDR_LIBGRIDR_SO_BUILD_TARGET)
	@echo "Updating pytest symlink..."
	@rm -f "$(GRIDR_LIBGRIDR_SO_PYTEST_TARGET_EXT)"
	@rm -f "$(GRIDR_LIBGRIDR_SO_PYTEST_TARGET)"
	@ln -s $(GRIDR_LIBGRIDR_SO_BUILD_TARGET) $(GRIDR_LIBGRIDR_SO_PYTEST_TARGET)

# Convenience phony alias so callers can still run `make build-rust`
.PHONY: build-rust
build-rust: $(GRIDR_LIBGRIDR_SO_BUILD_TARGET) ## build the rust project

.PHONY: test-rust
test-rust: $(GRIDR_VENV_SENTINEL) ## test rust code
	@echo "Test rust code..."
	#@source $(GRIDR_VENV)/bin/activate && cd $(GRIDR_RUST_WORKSPACE_PATH) && RUST_BACKTRACE=1 cargo test --workspace -- --nocapture
	@cd $(GRIDR_RUST_WORKSPACE_PATH) && RUST_BACKTRACE=1 cargo test --workspace -- --nocapture

.PHONY: cargo-lock-update
cargo-lock-update: ## Upgrade cargo lock
	@echo "Update cargo.lock..."
	@cd $(GRIDR_RUST_WORKSPACE_PATH) && cargo update --verbose

.PHONY: build-rust-doc
build-rust-doc: $(GRIDR_VENV_SENTINEL) ## build the rust documentation
	@echo "Building rust documentation..."
	@echo "Rust documentation location : $(GRIDR_LIBGRIDR_DOC_BUILD_PATH)"
	rm -rf $(GRIDR_LIBGRIDR_DOC_BUILD_PATH)
	@cd $(GRIDR_RUST_WORKSPACE_PATH) && cargo doc --workspace --no-deps --document-private-items


.PHONY: build-sphinx-doc
build-sphinx-doc: $(GRIDR_VENV_SENTINEL) $(GRIDR_LIBGRIDR_SO_PYTEST_TARGET) clean-sphinx-doc ## build the sphinx documentation
	@echo "Building sphinx documentation..."
	@echo "Sphinx documentation location : $(GRIDR_DOCS_ROOT_PATH)"
	@$(UV_RUN) sphinx-build -M html $(GRIDR_DOCS_ROOT_PATH)/source $(GRIDR_SPHINX_DOC_BUILD_PATH)


.PHONY: build-doc-figures
build-doc-figures: $(GRIDR_VENV_SENTINEL) $(GRIDR_LIBGRIDR_SO_PYTEST_TARGET) ## regenerate the figures of the sphinx documentation (GRIDR_DOC_FIGURES_MODE=all|stale|check)
	@echo "Building documentation figures..."
	@$(UV_RUN) python $(GRIDR_DOCS_ROOT_PATH)/scripts/build_figures.py --mode $(GRIDR_DOC_FIGURES_MODE)


.PHONY: test-python
test-python: $(GRIDR_VENV_SENTINEL) $(GRIDR_LIBGRIDR_SO_PYTEST_TARGET) ## perform tests on python code
	@echo "Testing..."
	@PYTHONPATH=$(ROOT_DIR)python:$(PYTHONPATH) $(UV_RUN) pytest --cov=python --cov-report=xml:.coverage-reports/coverage$(COVERAGE_REPORT_TAG).xml --cov-report=term --junitxml=report$(COVERAGE_REPORT_TAG).xml tests/python --ignore=tests/python/benchmarks --ignore=tests/python/regression


.PHONY: test-python-regression
test-python-regression: $(GRIDR_VENV_SENTINEL) $(GRIDR_LIBGRIDR_SO_PYTEST_TARGET) ## perform tests on python code
	@echo "Testing regression..."
	@PYTHONPATH=$(ROOT_DIR)python:$(PYTHONPATH) $(UV_RUN) pytest -s tests/python/regression 


.PHONY: test
test: test-rust test-python ## perform all tests

.PHONY: pylint
pylint: $(GRIDR_VENV_SENTINEL) ## call pylint
	@$(UV_RUN) pylint $(ROOT_DIR)python --recursive=y --rcfile=$(ROOT_DIR)pylintrc_RNC2015_D  --exit-zero --halt-on-invalid-sonar-rules n > $(ROOT_DIR)pylint_report.json


# Build package
.PHONY: build
build: $(GRIDR_VENV_SENTINEL) clean-build ## build package
	@echo "Build python package"
	@DIST_EXTRA_CONFIG=${BUILD_EXTRA_CONFIG} $(UV) --project $(ROOT_DIR) build --python $(GRIDR_VENV_PYTHON) --out-dir $(BUILD_DIST_OUTDIR)
	@echo "Set wheel for manylinux base on glibc version"
	@$(UV_RUN) auditwheel repair $(BUILD_DIST_OUTDIR)/*.whl --plat auto -w $(BUILD_DIST_OUTDIR)_fixed/

# Build the source distribution only (no compilation)
.PHONY: build-sdist
build-sdist: clean-build ## build the source distribution
	@$(UV) --project $(ROOT_DIR) build --sdist --out-dir $(BUILD_DIST_OUTDIR)

# Create NOTICE
.PHONY: check-licenses
check-licenses: build ## check licenses and generate NOTICE
	@echo "Check licenses"
	@echo "Create isolated venv to install built package"
	@rm -rf $(GRIDR_VENV_TEST_BUILD)
	@$(UV) venv --python $(GRIDR_VENV_PYTHON) $(GRIDR_VENV_TEST_BUILD)
	@$(UV) --project $(ROOT_DIR) export --no-hashes --no-emit-project --only-group notice --quiet | $(UV) pip install --python $(GRIDR_VENV_TEST_BUILD)/bin/python -r -
	@$(UV) pip install --python $(GRIDR_VENV_TEST_BUILD)/bin/python $(BUILD_DIST_OUTDIR)_fixed/gridr*.whl
	@$(GRIDR_VENV_TEST_BUILD)/bin/python $(GRIDR_SCRIPTS_PATH)/generate_notice.py

# Create NOTICE
.PHONY: check-licenses-rust-only
check-licenses-rust-only: build-rust ## check licenses and generate NOTICE
	@echo "Check licenses - Rust only"
	$(SHELL) $(GRIDR_SCRIPTS_PATH)/generate_rust_notice_gridr_only.sh

.PHONY: clean
clean: clean-build clean-pyc clean-test clean-sphinx-doc clean-venv ## remove all build, test, coverage and Python artifacts

.PHONY: clean-venv
clean-venv:
	@echo "+ $@"
	@rm -rf $(GRIDR_VENV_DIR)
	@rm -rf $(GRIDR_VENV_TEST_BUILD)

.PHONY: clean-build
clean-build:
	@echo "+ $@"
	@rm -fr dist*/
	@rm -fr build*/
	@rm -fr .eggs/
	@[ -d $(GRIDR_VENV_DIR) ] && find $(GRIDR_VENV_DIR) -name '*.egg-info' -exec rm -fr {} + || true
	@[ -d $(GRIDR_VENV_DIR) ] && find $(GRIDR_VENV_DIR) -name '*.egg' -exec rm -fr {} + || true
	@rm -fr rust/target
	@rm -f $(GRIDR_LIBGRIDR_SO_PYTEST_TARGET)

.PHONY: clean-pyc
clean-pyc:
	@echo "+ $@"
	@find . -type f -name "*.py[co]" -exec rm -fr {} +
	@find . -type d -name "__pycache__" -exec rm -fr {} +
	@find . -name '*~' -exec rm -fr {} +

.PHONY: clean-test
clean-test:
	@echo "+ $@"
	@rm -f .coverage
	@rm -rf .coverage.*
	@rm -rf coverage.xml
	@rm -fr htmlcov/
	@rm -fr .pytest_cache
	@rm -f pytest-report.xml
	@rm -f pylint-report.txt
	@rm -f debug.log

.PHONY: clean-sphinx-doc
clean-sphinx-doc:
	@echo "+ $@"
	@rm -rf $(GRIDR_SPHINX_DOC_BUILD_PATH)
	@rm -rf $(GRIDR_DOCS_ROOT_PATH)/source/_notebooks/generated

.PHONY: print_config
print_config: ## print configuration
	@echo "Found configuration "
	@echo " - uv : $(shell command -v $(UV))"
	@echo " - venv : $(GRIDR_VENV_DIR)"
	@echo " - cargo : ${CHECK_CARGO}"


RUST_BENCH_BASELINE ?= v0.8

.PHONY: rust-bench-save
rust-bench-save: ## Run rust benchmarks and save them as baseline
	@cd $(GRIDR_RUST_WORKSPACE_PATH)/gridr && CRITERION_HOME=$(GRIDR_RUST_BENCHMARKS_RESULTS_PATH) cargo bench -p gridr --bench interp -- --save-baseline $(RUST_BENCH_BASELINE)


.PHONY: rust-bench-compare
rust-bench: ## Run rust benchmarks 
	@cd $(GRIDR_RUST_WORKSPACE_PATH)/gridr && CRITERION_HOME=$(GRIDR_RUST_BENCHMARKS_RESULTS_PATH) cargo bench -p gridr --bench interp -- --baseline $(RUST_BENCH_BASELINE)
