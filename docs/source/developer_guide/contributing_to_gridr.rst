
.. _contributing_to_gridr:

=====================
Contributing to GRIDR
=====================

GRIDR is an open source software : don't hesitate to hack it and contribute !

Please go to `the GitHub repository <https://www.github.com/CNES/gridr>`_  for source code.

Read also `GRIDR Contribution guide <https://www.github.com/CNES/gridr/tree/main/CONTRIBUTING.md>`_ with `LICENCE <https://raw.githubusercontent.com/CNES/gridr/main/LICENSE>`_ and `Contributor Licence Agrements <https://github.com/CNES/gridr/tree/main/docs/source/CLA>`_.

**Contact:** |contact_email| 

Developer Install
=================

GRIDR uses `uv <https://docs.astral.sh/uv/>`_ to manage the Python environment and ``cargo`` to build the rust native library.
Install both before you start.

* Clone GRIDR repository from GitHub :

.. code-block:: console

    git clone https://github.com/CNES/gridr.git
    cd gridr
    make venv

``make venv`` creates the virtual environment in ``venv/venv_py<X.Y>`` and installs the locked dependencies of ``uv.lock``.

The name holds the Python version, making it possible to have several versions living side by side.
Select the version with ``UV_PYTHON`` (mandatory), for example ``UV_PYTHON=3.15 make venv``.

GRIDR itself is not installed withing the virtual environment. The tests and the documentation use the library built by ``make build-rust``.

Python environment and uv.lock
==============================

Dependency groups
-----------------
The runtime dependencies are in the ``[project]`` table of ``pyproject.toml``.
The development tools are in dependency groups of the same file:

* ``dev``: pytest, pre-commit and ruff.
* ``lint``: pylint and its plugins.
* ``docs``: Sphinx, Jupyter and the plotting libraries.
* ``build``: auditwheel.
* ``bench``: benchmark and regression test tools.
* ``notice``: pip-licenses, used only by ``make check-licenses``.

``make venv`` installs all the groups except ``notice``.

To install fewer groups, or to choose the Python interpreter, set a variable:

.. code-block:: console

    GRIDR_UV_SYNC_ARGS="--no-default-groups --group dev" make venv
    UV_PYTHON=3.13 make venv

The lock file
-------------
``uv.lock`` holds the exact version of every package, for all supported platforms and Python versions.
It also holds the version of GRIDR itself.
It is committed with the code and never edited by hand.

``make venv`` fails if ``uv.lock`` does not match ``pyproject.toml``.
In that case, run ``make lock`` and commit the result.

Add or change a dependency
--------------------------
Edit ``pyproject.toml``, or use ``uv add``.
Then update the lock and commit both files together:

.. code-block:: console

    make lock
    git add pyproject.toml uv.lock

Update the locked versions
--------------------------
To move all packages to their latest allowed versions:

.. code-block:: console

    make lock-upgrade

To move one package only, use ``uv lock --upgrade-package <name>``.
Review the diff of ``uv.lock``, run ``make test`` and commit it alone, with a message like ``build: update uv.lock``.

Release
-------
The release commit changes the version in ``pyproject.toml``.
Run ``make lock`` after the change and commit ``uv.lock`` with it.
The release workflow runs ``make lock-check`` and stops if the lock is outdated.

Package index
-------------
``uv.lock`` holds the PyPI index and the PyPI file URLs.
It must be the same on every site: GitHub, GitLab and your machine.
Do not put a mirror in it.
``make lock`` refuses to run when ``UV_DEFAULT_INDEX`` or ``UV_INDEX_URL`` is set.
It also fails when the lock holds a URL that is not a PyPI URL.
``make lock-check`` runs the same test.

If your network uses a PyPI mirror, declare it as a uv *proxy index*.
uv then looks up and downloads packages from the mirror, and the lock keeps the PyPI URLs.
This uv feature is in preview and needs uv 0.13.16 or later.
The project sets ``required-version`` for that reason: older versions ignore the settings without any error.

Put the mirror settings in your user file ``~/.config/uv/uv.toml``, not in the repository:

.. code-block:: toml

    preview-features = ["proxy-index"]
    system-certs = true

    [[proxy-index]]
    name = "mirror"
    url = "https://mirror.example.org/pypi/simple/"
    artifact-base-url = "https://mirror.example.org/pypi/packages/"
    proxy-for = "https://pypi.org/simple/"

The file path of a package must be the same after ``artifact-base-url`` as on PyPI.
The credentials come from ``UV_INDEX_MIRROR_USERNAME`` and ``UV_INDEX_MIRROR_PASSWORD``, where ``MIRROR`` is the proxy name.

Alternatively you can set the same values as environment variables:
+``UV_PREVIEW_FEATURES``, ``UV_PROXY_INDEX``, ``UV_PROXY_INDEX_MIRROR_PROXY_FOR`` and ``UV_PROXY_INDEX_MIRROR_ARTIFACT_BASE_URL``.


Coding guide
============

Here are some rules to apply when developing a new functionality:

* **Comments:** Include a comments ratio high enough and use explicit variables names. A comment by code block of several lines is necessary to explain a new functionality.
* **Test**: Each new functionality shall have a corresponding test in its module's test file. This test shall, if possible, check the function's outputs and the corresponding degraded cases.
* **Documentation**: All functions shall be documented (object, parameters, return values).
* **Use type hints**: Use the type hints provided by the `typing` python module.
* **Use doctype**: Follow sphinx default doctype for automatic API.
* **Quality code**: Correct project quality code errors with pre-commit automatic workflow (see below).
* **Factorization**: Factorize the code as much as possible. The command line tools shall only include the main workflow and rely on the cars python modules.
* **Be careful with user interface upgrade:** If major modifications of the user interface or of the tool's behaviour are done, update the user documentation (and the notebooks if necessary).
* **Logging and no print**: The usage of the `print()` function is forbidden: use the `logging` python standard module instead.
* **Limit classes**: If possible, limit the use of classes at one or 2 levels and opt for a functional approach when possible. The classes are reserved for data modelling if it is impossible to do so using `xarray` and for the good level of modularity.
* **Limit new dependencies**: Do not add new dependencies unless it is absolutely necessary, and only if it has a **permissive license**.

Pre-commit validation
=====================

A pre-commit validation can be installed with code quality tools (see below).
It is not installed by `make venv`: install it once in your clone, with the virtual environment active.

.. code-block:: console

  pre-commit install -t pre-commit # for commit rules
  pre-commit install -t pre-push   # for push rules

This installs the pre-commit hook in `.git/hooks/pre-commit` and `.git/hooks/pre-push`  from `.pre-commit-config.yaml <https://raw.githubusercontent.com/CNES/gridr/master/.pre-commit-config.yaml>`_ file configuration.

It is possible to test pre-commit before committing:

.. code-block:: console

  pre-commit run --all-files                        # Run all hooks on all files
  pre-commit run --files python/gridr/__init__.py   # Run all hooks on one file
  pre-commit run pylint                             # Run only pylint hook


Branching Strategy : a Strict Linear Variant of Trunk-Based Development
=======================================================================

Overview
--------
This section outlines our **Linear Branch Model**, a Git workflow designed to maintain a **clean, linear history** in the ``main`` branch. Unlike traditional branching models (e.g., GitFlow), this approach enforces strict rebase and squash rules to ensure:

- **No merge commits** in ``main``
- **No direct pushes** to ``main``
- **All changes** come from feature branches, rebased and squashed before merging

This model is inspired by **Trunk-Based Development** but with stricter rebase and squash requirements.

Main Branch: ``main``
---------------------
**Purpose**
  - The **only protected branch** in the repository
  - Represents the **stable, production-ready** state of the codebase
  - **Must always be linear** (no merge commits)

**Rules**

1. **No direct pushes**

   - All changes must come from feature branches
   - Use **fast-forward merges** where possible

2. **Rebase before merging**

   - Feature branches must be rebased onto ``main`` before merging
   - Use ``git rebase -i`` to squash unnecessary commits

3. **Fast-forward merges only**

   - If a fast-forward merge is not possible, the branch must be rebased further to resolve conflicts

Feature Branches
----------------
**Purpose**
  - Used for **all new development**
  - Must be **rebased and squashed** before merging into ``main``

**Rules**

1. **Create from ``main``**

   .. code-block:: bash

      git checkout main
      git fetch origin
      git rebase origin/main
      git checkout -b feature/your-feature

2. **Rebase before merging**

   - Fetch latest changes from remote:

   .. code-block:: bash

      git fetch origin

   - Rebase onto ``main`` to incorporate the latest changes:

   .. code-block:: bash

      git checkout feature/your-feature
      git rebase origin/main

   - Squash unnecessary commits with ``git rebase -i HEAD~N`` (replace ``N`` with the number of commits to squash)

3. **No ``WIP`` commits**

   - All commits must be **meaningful and final**
   - Use ``git commit --amend`` to fix commit messages

4. **Force push after rebase**

   - After rebasing, force push to update the remote branch:

   .. code-block:: bash

      git push origin feature/your-feature --force-with-lease

Workflow Steps
--------------

1. **Create a Feature Branch**

.. code-block:: bash

   git checkout main
   git fetch origin
   git rebase origin/main
   git checkout -b xx-your-feature  # Prefix with issue number if related to an issue

Open a Merge Request as soon as possible with:
   - Title: ``WIP: [Feature] xx-your-feature`` (if work in progress)
   - Description: Short description of changes + ``Closes #xx`` if related to an issue

2. **Develop Your Feature**

   - Make changes and commit them with clear, descriptive messages
   - Avoid ``WIP`` or temporary commits
   - Each commit should represent a complete, testable change

3. **Prepare for Merge**

   a. **Fetch latest changes**:

      .. code-block:: bash

         git fetch origin

   b. **Rebase onto main**:

      .. code-block:: bash

         git checkout xx-your-feature
         git rebase origin/main

   c. **Squash commits** (if needed):

      .. code-block:: bash

         git rebase -i HEAD~N  # Replace N with number of commits to squash

      In the interactive editor:
        - Mark commits with ``squash``
        - Example:

      .. code-block:: bash

         pick abc123 First commit
         squash def456 Second commit

4. **Force Push**

.. code-block:: bash

   git push origin xx-your-feature --force-with-lease

5. **Finalize Merge via GitHub**

   - After preparing your branch (rebased and squashed):
   - Go to GitHub and create/access the Pull Request
   - Ensure all checks pass.
   - Remove ``WIP:`` prefix from the title if present
   - Request review from at least one maintainer
   - Wait for approval from a maintainer
   - Once approved, click "Merge pull request" button
   - Delete the feature branch after successful merge

   .. note::
      - The actual merge operation requires maintainer approval
      - The commands below are for local cleanup after merge
      - Maintainers can merge directly after approval

.. code-block:: bash

   git fetch origin
   git checkout main
   git rebase origin/main
   git branch -d xx-your-feature  # Delete local branch

Important Rules
---------------

1. **Protected Main Branch**

   - Any code modification requires a Merge Request
   - It is forbidden to push patches directly into main
   - This branch is protected against direct pushes

2. **Merge Request Best Practices**

   - Open Merge Requests as soon as possible to inform developers
   - Use ``WIP:`` prefix for work in progress to prevent accidental merges
   - Provide a short description of proposed changes
   - Link to issues using ``Closes #xx``
   - Prefix branch names with issue numbers (``xx-``)

3. **Commit Quality**

   - No temporary or WIP commits in final branch
   - Each commit must be meaningful and testable
   - Use ``git commit --amend`` to fix commit messages
   - Squash unnecessary commits before merging
   

Documentation
=============

GRIDR contains its Sphinx Documentation in the code in docs directory.

To generate documentation, use:

.. code-block:: console

  make build-sphinx-doc

The documentation is then build in docs/build directory and can be consulted with a web browser.

Documentation can be edited in docs/source/ RST files.

Generated figures
-----------------

Some pages show figures produced by a script, for instance ``docs/scripts/antialiasing_figures.py`` for the antialiasing
pages, whose code lives in the package ``docs/scripts/aa_figures``. The scripts are listed in
``docs/source/figures_list.json``. Their figures and the ``results.json`` file holding the numbers quoted on the page
are committed next to the images, and are not regenerated at every build.

``results.json`` records, for each step of a script, the SHA-256 of the files it depends on: the modules of the script
it uses and the GridR modules. The documentation build compares them with the current files and warns about the
figures that are missing or out of date. To regenerate them:

.. code-block:: console

  make build-doc-figures                              # all figures
  make build-doc-figures GRIDR_DOC_FIGURES_MODE=stale # missing or out of date only
  make build-doc-figures GRIDR_DOC_FIGURES_MODE=check # report only

The documentation build can also regenerate them, with ``GRIDR_DOC_BUILD_FIGURES=stale`` (or ``all``) in the environment
or ``sphinx-build -D gridr_build_figures=stale``. A single script accepts ``--only`` to run some of its figures, and
``--list`` to list them:

.. code-block:: console

  python docs/scripts/antialiasing_figures.py --only fig_moire fig_nyquist

Jupyter notebooks
=================

GRIDR contains notebooks in tutorials directory.


Python Code quality
===================

GRIDR uses `Ruff`_ for all Python code quality checks, including linting and formatting.

Ruff
----
`Ruff`_ is an extremely fast Python linter and code formatter, written in Rust.

Configuration
-------------
GRIDR ``ruff`` configuration (both for linting and formatting) is centralized in `pyproject.toml`.

Usage
-----
`Ruff`_ can be used to check for linting errors, formatting issues, or to automatically fix them.

**Linting**
~~~~~~~~~~~
To check for linting errors:

.. code-block:: console

  ruff check python/gridr tests/python  # Check code for linting errors

To automatically fix fixable errors (like unused imports or sorting):

.. code-block:: console

  ruff check --fix python/gridr tests/python

To ignore specific rules on a line, use the ``# noqa: <RULE_CODE>`` comment (e.g., ``# noqa: RUF012``).

**Formatting**
~~~~~~~~~~~~~~
To check if the code follows the defined formatting rules:

.. code-block:: console

  ruff format --check python/gridr tests/python

To apply formatting changes:

.. code-block:: console

  ruff format python/gridr tests/python

To skip formatting on a specific block, use ``# fmt: off`` and ``# fmt: on``.

Tests
======

GRIDR includes a set of tests executed with `pytest <https://docs.pytest.org/>`_ tool.

To launch tests:

.. code-block:: console

    make test

Rust tests
----------

**Unit tests**
~~~~~~~~~~~~~~
Unit tests live in their module (`#[cfg(test)] mod tests`) or in a sibling `*_test.rs` 
file of the same module. The may use crate internals.
Shared helpers for unit tests are `#[cfg(test)]` modules under `rust/gridr/src/`.

**Integration tests**
~~~~~~~~~~~~~~~~~~~~~
Integration tests live in `rust/gridr/tests/`. Each file is compiled as a separate crate
and only sees the public API.
Helpers shared by several integration tests go in `rust/gridr/tests/common/mod.rs`

**Benchmarks**
~~~~~~~~~~~~~~
Benchmarks live in `rust/gridr/benches`.
