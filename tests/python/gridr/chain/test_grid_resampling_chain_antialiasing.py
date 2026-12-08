#
# Copyright (c) 2024-2026 Centre National d'Etudes Spatiales (CNES).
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
"""Tests of the antialiasing option of basic_grid_resampling_chain."""

import json

import numpy as np
import pytest
import rasterio

from gridr.chain.grid_resampling_chain import (
    ANTIALIASING_KERNEL_FILE,
    ANTIALIASING_TRACE_FILE,
    AntialiasingGridSampling,
    basic_grid_resampling_chain,
    read_grid_nodes,
)
from gridr.core.filter.antialiasing.reciprocal_cell import ReciprocalCellFilter
from gridr.core.grid.grid_commons import grid_full_resolution_shape
from gridr.core.grid.grid_resampling import array_grid_resampling
from gridr.io.common import GridRIOMode, safe_raster_open

SRC = np.random.default_rng(0).random((2, 150, 170))
KERNEL, _ = ReciprocalCellFilter().design(3.0 * np.eye(2))


def decimation_grid(resolution=1, curved=False):
    """Grid of a decimation by 3 inside the source, a node every ``resolution`` px."""
    i, j = np.mgrid[0 : 44 // resolution + 1, 0 : 52 // resolution + 1] * resolution
    row, col = 3.0 * i + 4.0, 3.0 * j + 4.0
    if curved:
        # slowly varying scale: W changes over the grid
        row, col = row + 1e-3 * col**2 / 3.0, col + 1e-3 * row**2 / 3.0
    return row, col


def write(path, array, dtype=None):
    """Write a 2D or 3D array to a GeoTIFF."""
    array = array if array.ndim == 3 else array[np.newaxis]
    profile = {
        "driver": "GTiff",
        "height": array.shape[1],
        "width": array.shape[2],
        "count": array.shape[0],
        "dtype": dtype or array.dtype,
    }
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(array)
    return path


def run_chain(tmp_path, grid, resolution=1, src_mask=None, grid_mask=None, **kwargs):
    """Run the chain on small strips and tiles, return the output and its mask."""
    grid_path = write(tmp_path / "grid.tif", np.stack(grid))
    grid_mask_path = src_mask_path = None
    if grid_mask is not None:
        grid_mask_path = write(tmp_path / "grid_mask.tif", grid_mask)
    if src_mask is not None:
        src_mask_path = write(tmp_path / "src_mask.tif", src_mask)
    src_path = write(tmp_path / "src.tif", SRC)
    shape = grid_full_resolution_shape(grid[0].shape, (resolution, resolution))
    out_profile = {"driver": "GTiff", "height": shape[0], "width": shape[1]}

    # set default if not already passed in kwargs
    kwargs.setdefault("boundary_condition", "reflect")
    kwargs.setdefault("trust_padding", True)

    with (
        rasterio.open(grid_path) as grid_ds,
        rasterio.open(src_path) as src_ds,
        safe_raster_open(src_mask_path) as src_mask_ds,
        safe_raster_open(grid_mask_path) as grid_mask_ds,
        rasterio.open(
            tmp_path / "out.tif", "w", count=2, dtype="float64", **out_profile
        ) as out_ds,
        rasterio.open(
            tmp_path / "mask.tif", "w", count=1, dtype="uint8", **out_profile
        ) as mask_out_ds,
    ):
        basic_grid_resampling_chain(
            grid_ds=grid_ds,
            grid_row_coords_band=1,
            grid_col_coords_band=2,
            grid_resolution=(resolution, resolution),
            array_src_ds=src_ds,
            array_src_bands=[1, 2],
            array_out_ds=out_ds,
            interp="cubic",
            nodata_out=0,
            array_src_mask_ds=src_mask_ds,
            array_src_mask_band=1,
            array_src_mask_validity_pair=(1, 0),
            grid_mask_in_ds=grid_mask_ds,
            grid_mask_in_band=1,
            grid_mask_in_unmasked_value=1,
            mask_out_ds=mask_out_ds,
            io_strip_size=20,
            io_strip_size_target=GridRIOMode.OUTPUT,
            tile_shape=(12, 16),
            **kwargs,
        )

    with (
        rasterio.open(tmp_path / "out.tif") as out_ds,
        rasterio.open(tmp_path / "mask.tif") as mask_ds,
    ):
        return out_ds.read(), mask_ds.read(1)


def run_core(grid, resolution=1, src_mask=None, grid_mask=None, **kwargs):
    """Resample the whole source in standalone mode."""

    # set default if not already passed in kwargs
    kwargs.setdefault("boundary_condition", "reflect")
    kwargs.setdefault("trust_padding", True)

    return array_grid_resampling(
        interp="cubic",
        array_in=SRC,
        grid_row=grid[0],
        grid_col=grid[1],
        grid_resolution=(resolution, resolution),
        array_out=None,
        array_in_mask=src_mask,
        grid_mask=grid_mask,
        array_out_mask=True,
        **kwargs,
    )


class TestChainAntialiasing:
    """Antialiasing in the resampling chain."""

    @pytest.mark.parametrize("resolution", [1, 4])
    @pytest.mark.parametrize("antialiasing", [ReciprocalCellFilter(), KERNEL])
    def test_same_as_core(self, tmp_path, antialiasing, resolution):
        """The chain gives the output of the core, whatever the tiling."""
        grid = decimation_grid(resolution)
        ref, ref_mask = run_core(grid, resolution, antialiasing=antialiasing)
        out, mask = run_chain(tmp_path, grid, resolution, antialiasing=antialiasing)
        np.testing.assert_allclose(out, ref, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(mask, ref_mask)

    @pytest.mark.parametrize("matrix", ["least-square-fit", "longest-distance"])
    def test_curved_grid(self, tmp_path, matrix):
        """One filter is resolved on the whole grid: no seam between tiles."""
        grid = decimation_grid(curved=True)
        kwargs = {"antialiasing": ReciprocalCellFilter(), "antialiasing_matrix": matrix}
        ref, _ = run_core(grid, **kwargs)
        out, _ = run_chain(tmp_path, grid, **kwargs)
        np.testing.assert_allclose(out, ref, rtol=0, atol=1e-12)

    @pytest.mark.parametrize("matrix", ["least-square-fit", "longest-distance"])
    def test_node_step(self, tmp_path, matrix):
        """W estimated on one node out of a few, invalid nodes skipped, is exact."""
        grid = decimation_grid(resolution=2)
        grid_mask = np.ones(grid[0].shape, np.uint8)
        grid_mask[4:6, 8:10] = 0
        grid_mask[0, 0] = 0
        trace_dir = tmp_path / "traces"
        kwargs = {"antialiasing": ReciprocalCellFilter(), "antialiasing_matrix": matrix}
        ref, ref_mask = run_core(grid, 2, grid_mask=grid_mask, **kwargs)
        out, mask = run_chain(
            tmp_path,
            grid,
            2,
            grid_mask=grid_mask,
            antialiasing_grid_sampling=AntialiasingGridSampling(node_step=(2, 3)),
            trace_dir=trace_dir,
            **kwargs,
        )
        np.testing.assert_array_equal(mask, ref_mask)
        valid = mask == 1
        np.testing.assert_allclose(out[:, valid], ref[:, valid], rtol=0, atol=1e-12)
        trace = json.loads((trace_dir / "antialiasing.json").read_text())
        assert trace["grid_sampling"] == {"scope": "global", "node_step": [2, 3]}

    def test_mask(self, tmp_path):
        """Invalid source samples invalidate the outputs reached by the kernel."""
        grid = decimation_grid()
        src_mask = np.ones(SRC.shape[1:], np.uint8)
        src_mask[70:73, 80:83] = 0
        ref, ref_mask = run_core(grid, src_mask=src_mask, antialiasing=KERNEL)
        out, mask = run_chain(tmp_path, grid, src_mask=src_mask, antialiasing=KERNEL)
        np.testing.assert_array_equal(mask, ref_mask)
        assert np.sum(mask == 0) > 9
        valid = mask == 1
        np.testing.assert_allclose(out[:, valid], ref[:, valid], rtol=0, atol=1e-12)

    def test_untrusted_border(self, tmp_path):
        """Without boundary condition, outputs near the source border are invalid."""
        grid = decimation_grid()
        kwargs = {"boundary_condition": None, "trust_padding": False}
        _, ref_mask = run_core(grid, antialiasing=KERNEL, **kwargs)
        _, mask = run_chain(tmp_path, grid, antialiasing=KERNEL, **kwargs)
        np.testing.assert_array_equal(mask, ref_mask)
        assert mask[0, 0] == 0 and mask[20, 20] == 1

    def test_trace_json(self, tmp_path):
        """The antialiasing trace is written as JSON in the trace directory."""
        grid = decimation_grid()
        trace_dir = tmp_path / "traces"
        run_chain(
            tmp_path, grid, antialiasing=ReciprocalCellFilter(), trace_dir=trace_dir
        )
        trace = json.loads((trace_dir / "antialiasing.json").read_text())
        assert trace["method"] == "ReciprocalCellFilter"
        assert trace["parameters"]["aliasing_tolerance"] == 0.1
        assert trace["transition_matrix_estimation"] == "least-square-fit"
        np.testing.assert_allclose(trace["transition_matrix"], 3 * np.eye(2), atol=1e-9)
        assert trace["kernel_filter"]["shape"] == list(KERNEL.kernel.shape)
        assert trace["design_diagnostics"]["accuracy_met"] is True

        run_chain(tmp_path, grid, antialiasing=KERNEL, trace_dir=trace_dir)
        trace = json.loads((trace_dir / "antialiasing.json").read_text())
        assert trace["method"] == "KernelFilter"
        assert trace["kernel_filter"]["margins"] == list(KERNEL.margins())
        assert "transition_matrix" not in trace

    def test_trace_kernel(self, tmp_path):
        """The applied kernel is written to the trace directory, centered at (0, 0)."""
        trace_dir = tmp_path / "traces"
        run_chain(tmp_path, decimation_grid(), antialiasing=KERNEL, trace_dir=trace_dir)
        trace = json.loads((trace_dir / ANTIALIASING_TRACE_FILE).read_text())
        assert trace["kernel_filter"]["file"] == ANTIALIASING_KERNEL_FILE
        with rasterio.open(trace_dir / ANTIALIASING_KERNEL_FILE) as ds:
            np.testing.assert_array_equal(ds.read(1), KERNEL.kernel)
            hr, hc = KERNEL.kernel.shape[0] // 2, KERNEL.kernel.shape[1] // 2
            assert ds.xy(hr, hc) == (0.0, 0.0)

    def test_no_trace_without_antialiasing(self, tmp_path):
        """No antialiasing trace is written without antialiasing."""
        run_chain(tmp_path, decimation_grid(), trace_dir=tmp_path / "traces")
        assert not (tmp_path / "traces" / "antialiasing.json").exists()
        assert not (tmp_path / "traces" / ANTIALIASING_KERNEL_FILE).exists()

    def test_errors(self, tmp_path):
        """Invalid antialiasing arguments are rejected."""
        grid = decimation_grid()
        with pytest.raises(TypeError):
            run_chain(tmp_path, grid, antialiasing="reciprocal_cell")
        with pytest.raises(ValueError, match="antialiasing_matrix"):
            run_chain(
                tmp_path,
                grid,
                antialiasing=ReciprocalCellFilter(),
                antialiasing_matrix=np.zeros((2, 2)),
            )
        with pytest.raises(TypeError):
            run_chain(tmp_path, grid, antialiasing_grid_sampling=(1, 1))
        with pytest.raises(ValueError, match="node_step"):
            run_chain(
                tmp_path,
                grid,
                antialiasing=ReciprocalCellFilter(),
                antialiasing_grid_sampling=AntialiasingGridSampling(node_step=50),
            )

    @pytest.mark.parametrize(
        "kwargs", [{"scope": "tile"}, {"node_step": 0}, {"node_step": (1, 2, 3)}]
    )
    def test_grid_sampling_errors(self, kwargs):
        """Invalid grid sampling settings are rejected."""
        with pytest.raises(ValueError):
            AntialiasingGridSampling(**kwargs)

    def test_read_grid_nodes(self, tmp_path):
        """The nodes read form a regular grid, the irregular last lines dropped."""
        grid = np.arange(12 * 14, dtype=np.float64).reshape(12, 14)
        with rasterio.open(write(tmp_path / "grid.tif", grid)) as ds:
            win = np.array([[1, 11], [2, 13]])
            nodes = read_grid_nodes(ds, 1, win, (2, 4))
            np.testing.assert_array_equal(nodes, grid[1:12:2, 2:14:4][:, :3])
            np.testing.assert_array_equal(
                read_grid_nodes(ds, 1, win, (1, 1)), grid[1:12, 2:14]
            )
