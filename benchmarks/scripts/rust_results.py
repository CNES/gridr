#
# Copyright (c) 2026 Centre National d'Etudes Spatiales (CNES).
#
# This file is part of GRIDR
# (see https://github.com/CNES/gridr).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""
benchmarks/scripts/rust_results.py

Load the criterion results written by bench_rust.py into pandas DataFrames.

parse_results.py does not keep the number of points of each iteration, so
the times cannot be expressed per interpolated point. This module reads the
JSON files directly.

Library usage:
    from rust_results import load_dir, select_run, check_runs

    df = load_dir("results/criterion/")
    old = select_run(df, "v0.7.0")
    new = select_run(df, "v0.8.0")
    check_runs("results/criterion/", old, new)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# Interpolators, ordered by kernel size.
METHODS = [
    "nearest",
    "linear",
    "cubic",
    "bspline3",
    "bspline5",
    "bspline7",
    "bspline9",
    "bspline11",
]

# Scenarios of benches/interp.rs, with a short description.
SCENARIOS = {
    "regular": "rotated and zoomed regular grid",
    "random": "uniformly random positions",
    "regular_masked": "regular, 2 % invalid input pixels",
    "regular_mask30": "regular, 30 % invalid input pixels",
    "aligned_mask10": "integer rows, 10 % invalid pixels",
    "integer_mask10": "integer rows and columns, 10 % invalid pixels",
    "border": "positions near the array borders",
    "border_mask10": "border, 10 % invalid pixels",
    "nocheck_mask10": "regular, 10 % invalid pixels, no bounds check",
}


def ordered(present, reference):
    """
    Order the values of `present` like `reference`, unknown values last.

    Parameters
    ----------
    present : iterable of str
        Values found in the data.
    reference : list of str
        Wanted order.

    Returns
    -------
    list of str
        The values of `present`, sorted.
    """
    present = set(present)
    known = [v for v in reference if v in present]
    return known + sorted(present - set(known))


def method_colors(methods):
    """
    Give one color to each method.

    Parameters
    ----------
    methods : list of str
        Method names.

    Returns
    -------
    dict
        Method name -> RGBA color.
    """
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("tab20")
    return {m: cmap(i % 20) for i, m in enumerate(methods)}


def load_file(path):
    """
    Load one criterion JSON file written by bench_rust.py.

    All times are expressed in ns per interpolated point.

    Parameters
    ----------
    path : str or Path
        Result file.

    Returns
    -------
    pd.DataFrame
        One row per benchmark named 'interp/<method>/<scenario>/<policy>'.
        Columns: source_file, datetime, lib_version, git_commit, method,
        scenario, policy, ns_med, ns_q1, ns_q3, ns_min, ns_max, ns_lo,
        ns_hi (confidence interval of the median) and samples (one time per
        criterion sample, as a numpy array).
    """
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    info = data["machine_info"]
    when = pd.to_datetime(data["datetime"], utc=True)
    rows = []
    for bench in data["benchmarks"]:
        parts = bench["name"].split("/")
        if len(parts) != 4:
            continue
        extra = bench["extra_info"]
        npts = extra["elements_per_iteration"]
        stats = bench["stats"]
        ci = extra["criterion_estimates_ns"]["median"]
        samples = extra["criterion_samples"]
        per_sample = np.array(samples["times_ns"]) / np.array(samples["iters"])
        rows.append(
            {
                "source_file": path.name,
                "datetime": when,
                "lib_version": info["lib_version"],
                "git_commit": info["git_commit"][:8],
                "method": parts[1],
                "scenario": parts[2],
                "policy": parts[3],
                "ns_med": stats["median"] * 1e9 / npts,
                "ns_q1": stats["q1"] * 1e9 / npts,
                "ns_q3": stats["q3"] * 1e9 / npts,
                "ns_min": stats["min"] * 1e9 / npts,
                "ns_max": stats["max"] * 1e9 / npts,
                "ns_lo": ci["lower_bound"] / npts,
                "ns_hi": ci["upper_bound"] / npts,
                "samples": per_sample / npts,
            }
        )
    return pd.DataFrame(rows)


def load_dir(directory, pattern="**/*.json"):
    """
    Load every criterion JSON file found under a directory.

    Parameters
    ----------
    directory : str or Path
        Directory searched recursively.
    pattern : str
        Glob pattern of the files.

    Returns
    -------
    pd.DataFrame
        The rows of all files (see load_file).
    """
    frames = []
    for path in sorted(Path(directory).glob(pattern)):
        try:
            df = load_file(path)
        except (KeyError, ValueError) as exc:
            print(f"  Cannot load {path.name}: {exc}")
            continue
        if not df.empty:
            print(f"  {path.name}  ({len(df)} benchmarks)")
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no criterion result under {directory}")
    return pd.concat(frames, ignore_index=True)


def select_run(df, version):
    """
    Extract the most recent run of a version.

    Parameters
    ----------
    df : pd.DataFrame
        Output of load_dir.
    version : str
        Library version, with or without leading 'v'.

    Returns
    -------
    pd.DataFrame
        The rows of the latest file of that version.
    """
    wanted = version.lstrip("v")
    sub = df[df["lib_version"].str.lstrip("v") == wanted]
    if sub.empty:
        known = sorted(df["lib_version"].unique())
        raise ValueError(f"no result for {version}, available: {known}")
    latest = sub.loc[sub["datetime"].idxmax(), "source_file"]
    sub = sub[sub["source_file"] == latest].copy()
    print(f"{version}: {latest}  ({len(sub)} rows)")
    return sub


def run_info(directory, df):
    """
    Read the hardware and build description stored in a result file.

    Parameters
    ----------
    directory : str or Path
        Directory searched recursively for the file.
    df : pd.DataFrame
        Output of select_run.

    Returns
    -------
    dict
        CPU, cores, frequency, caches, flags, compiler, criterion, build
        flags, benchmark source and available memory.
    """
    path = next(Path(directory).rglob(df["source_file"].iloc[0]))
    with open(path, encoding="utf-8") as f:
        info = json.load(f)["machine_info"]
    return {
        "cpu": info["cpu"]["brand_raw"],
        "cores": info["cpu"]["count"],
        "freq_ghz": float(info["cpu_hz_actual"].split()[0]),
        "l2_cache": info["cpu_l2_cache"],
        "l3_cache": info["cpu_l3_cache"],
        "flags": " ".join(sorted(info["cpu_flags"])),
        "rustc": info["rustc_version"],
        "criterion": info["criterion_version"],
        "rustflags": info["rustflags"],
        "profile": info["cargo_profile"],
        "bench_source": info.get("bench_source_commit", "")[:8],
        "mem_avail_gb": info["memory_available_gb"],
    }


def check_runs(directory, df_old, df_new, freq_tol=0.03):
    """
    Compare the hardware and the build of two runs, one line per field.

    Fields must be equal, except the frequency (relative tolerance
    freq_tol). The available memory is only informative: it is the free
    memory at the start of the run, not the installed memory. A different
    'bench_source' means that the benchmark code was not the same.

    Parameters
    ----------
    directory : str or Path
        Directory containing the JSON files.
    df_old, df_new : pd.DataFrame
        Output of select_run.
    freq_tol : float
        Accepted relative difference of the CPU frequency.
    """
    old = run_info(directory, df_old)
    new = run_info(directory, df_new)
    for key in old:
        a, b = old[key], new[key]
        if key == "mem_avail_gb":
            status = "info"
        elif key == "freq_ghz":
            status = "ok  " if abs(a - b) <= freq_tol * a else "DIFF"
        else:
            status = "ok  " if a == b else "DIFF"
        print(f"{status}  {key:13} {a!s:45} {b!s}")


def version_label(df):
    """
    Build a short label such as 'v0.7.0 (38a6312)'.

    Parameters
    ----------
    df : pd.DataFrame
        Output of select_run.

    Returns
    -------
    str
        Version label.
    """
    version = df["lib_version"].iloc[0].lstrip("v")
    return f"v{version} ({df['git_commit'].iloc[0][:7]})"
