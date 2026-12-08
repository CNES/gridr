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
"""Tests of the antialiasing option of array_grid_resampling."""

import numpy as np
import pytest

from gridr.core.convolution.fft_filtering import fft_array_filter
from gridr.core.filter.antialiasing.reciprocal_cell import ReciprocalCellFilter
from gridr.core.grid.grid_resampling import array_grid_resampling

BSPLINE = {"epsilon": 1e-6, "mask_influence_threshold": 1}
SRC = np.random.default_rng(0).random((120, 140))
KERNEL, _ = ReciprocalCellFilter().design(3.0 * np.eye(2))


def decimation_grid(step, resolution=1):
    """Grid of a decimation by 3, 37 x 45 pixels, nodes every ``resolution`` pixels."""
    # every target lies inside the source: the standalone padding only covers
    # the neighborhood of those targets
    i, j = np.mgrid[0 : 36 // resolution + 1, 0 : 44 // resolution + 1]
    return step * i + 1.0, step * j + 1.0


def resample(src, grid, resolution=1, **kwargs):
    """Resample with the cubic interpolator and a reflected border by default."""
    kwargs.setdefault("interp", "cubic")
    kwargs.setdefault("boundary_condition", "reflect")
    return array_grid_resampling(
        array_in=src,
        grid_row=grid[0],
        grid_col=grid[1],
        grid_resolution=(resolution, resolution),
        array_out=None,
        **kwargs,
    )


def prefilter(src, boundary="reflect"):
    """Prefilter the source upstream, on the whole array."""
    return np.ascontiguousarray(
        fft_array_filter(src, KERNEL.kernel, boundary=boundary).data
    )


class TestAntialiasing:
    """Antialiasing in standalone mode."""

    @pytest.mark.parametrize("boundary", ["reflect", "edge", "symmetric"])
    @pytest.mark.parametrize("antialiasing", [ReciprocalCellFilter(), KERNEL])
    def test_same_as_upstream_prefilter(self, antialiasing, boundary):
        """Standalone prefiltering gives the output of a prefilter applied upstream."""
        grid = decimation_grid(3.0)
        ref, _ = resample(prefilter(SRC, boundary), grid, boundary_condition=boundary)
        out, _ = resample(
            SRC, grid, boundary_condition=boundary, antialiasing=antialiasing
        )
        np.testing.assert_allclose(out, ref, rtol=0, atol=1e-13)

    @pytest.mark.parametrize("interp", ["linear", "bspline3", "bspline5"])
    def test_same_as_upstream_prefilter_interp(self, interp):
        """The equivalence holds for other interpolators, B-spline included."""
        grid = decimation_grid(3.0)
        kwargs = {
            "interp": interp,
            "interp_kwargs": BSPLINE if "bspline" in interp else None,
        }
        ref, _ = resample(prefilter(SRC), grid, **kwargs)
        out, _ = resample(SRC, grid, antialiasing=KERNEL, **kwargs)
        np.testing.assert_allclose(out, ref, rtol=0, atol=1e-13)

    def test_low_resolution_grid(self):
        """The filter is built and applied for a grid given at a lower resolution."""
        grid = decimation_grid(12.0, resolution=4)
        ref, _ = resample(prefilter(SRC), grid, resolution=4)
        out, _ = resample(SRC, grid, resolution=4, antialiasing=ReciprocalCellFilter())
        np.testing.assert_allclose(out, ref, rtol=0, atol=1e-13)

    @pytest.mark.parametrize("matrix", [3.0 * np.eye(2), "longest-distance", "least-square-fit"])
    def test_matrix(self, matrix):
        """W given or estimated gives the default estimation on a regular grid."""
        grid = decimation_grid(3.0)
        ref, _ = resample(SRC, grid, antialiasing=ReciprocalCellFilter())
        out, _ = resample(
            SRC, grid, antialiasing=ReciprocalCellFilter(), antialiasing_matrix=matrix
        )
        np.testing.assert_allclose(out, ref, rtol=0, atol=1e-13)

    def test_diagnostics(self):
        """The diagnostics are returned on request, None without a specification."""
        grid = decimation_grid(3.0)
        _, _, diag = resample(
            SRC,
            grid,
            antialiasing=ReciprocalCellFilter(),
            return_antialiasing_diagnostics=True,
        )
        assert diag.transition_matrix_estimation == "least-square-fit"
        np.testing.assert_allclose(diag.transition_matrix, 3.0 * np.eye(2), atol=1e-12)
        assert diag.design_diagnostics.accuracy_met
        np.testing.assert_allclose(diag.kernel_filter.kernel, KERNEL.kernel, atol=1e-12)

        _, _, diag = resample(
            SRC,
            grid,
            antialiasing=ReciprocalCellFilter(),
            antialiasing_matrix=3.0 * np.eye(2),
            return_antialiasing_diagnostics=True,
        )
        assert diag.transition_matrix_estimation == "given"

        for antialiasing in (None, KERNEL):
            result = resample(
                SRC,
                grid,
                antialiasing=antialiasing,
                return_antialiasing_diagnostics=True,
            )
            assert result[2] is None
        assert len(resample(SRC, grid, antialiasing=ReciprocalCellFilter())) == 2

    def test_no_filter_for_a_zoom(self):
        """A zoom needs no filter: the output is left unchanged."""
        i, j = np.mgrid[0:50, 0:50]
        grid = (0.5 * i + 3.0, 0.5 * j + 3.0)
        ref, _ = resample(SRC, grid)
        out, _, diag = resample(
            SRC,
            grid,
            antialiasing=ReciprocalCellFilter(),
            return_antialiasing_diagnostics=True,
        )
        np.testing.assert_array_equal(out, ref)
        assert diag.design_diagnostics.filter_required is False

    def test_mask(self):
        """Invalid samples invalidate every output whose kernel support reaches them."""
        grid = decimation_grid(3.0)
        mask = np.ones(SRC.shape, np.uint8)
        mask[60:63, 70:73] = 0
        ref, ref_mask = resample(
            prefilter(SRC), grid, array_in_mask=mask, array_out_mask=True
        )
        out, out_mask = resample(
            SRC, grid, array_in_mask=mask, array_out_mask=True, antialiasing=KERNEL
        )
        # output (13, 23) reads row 40, column 70: 20 rows from the hole, within
        # the 28 pixels of the kernel margin
        assert ref_mask[13, 23] == 1 and out_mask[13, 23] == 0
        assert out_mask[2, 2] == 1
        valid = out_mask == 1
        np.testing.assert_allclose(out[valid], ref[valid], rtol=0, atol=1e-13)

    def test_trusted_padding_outside_source(self):
        """Outside the source, a trusted padding validates no more outputs than without filter."""
        row, col = decimation_grid(3.0)
        # the first rows target up to 20 rows above the source
        grid = (row - 21.0, col)
        kwargs = {"boundary_condition": "edge", "trust_padding": True}
        _, mask = resample(SRC, grid, array_out_mask=True, **kwargs)
        out, aa_mask = resample(
            SRC, grid, array_out_mask=True, antialiasing=KERNEL, **kwargs
        )
        # mask with and without antialiasing must be the same
        assert aa_mask[0, 0] == 0
        np.testing.assert_array_equal(aa_mask, mask)
        # the valid outputs must also hold the right values, up to the border: the
        # reference filters a source padded far beyond the kernel margins. In that
        # case no sample it reads comes from the internal zeros of the convolution
        pad = 60
        src_pad = prefilter(np.pad(SRC, pad, mode="edge"), boundary="none")
        ref, _ = resample(src_pad, (grid[0] + pad, grid[1] + pad))
        valid = aa_mask == 1
        np.testing.assert_allclose(out[valid], ref[valid], rtol=0, atol=1e-13)

    def test_untrusted_border(self):
        """Without boundary condition, outputs near the source border are invalid."""
        grid = decimation_grid(3.0)
        kwargs = {"boundary_condition": None, "trust_padding": False}
        _, mask = resample(SRC, grid, array_out_mask=True, **kwargs)
        _, aa_mask = resample(
            SRC, grid, array_out_mask=True, antialiasing=KERNEL, **kwargs
        )
        assert mask[0, 0] == 1 and aa_mask[0, 0] == 0
        assert aa_mask[20, 20] == 1

    def test_errors(self):
        """Invalid antialiasing arguments are rejected."""
        grid = decimation_grid(3.0)
        with pytest.raises(ValueError, match="standalone"):
            resample(SRC, grid, standalone=False, antialiasing=KERNEL)
        with pytest.raises(TypeError):
            resample(SRC, grid, antialiasing="reciprocal_cell")
        for matrix in ("affine", np.eye(3), np.zeros((2, 2)), [[np.nan, 0], [0, 1]]):
            with pytest.raises(ValueError, match="antialiasing_matrix"):
                resample(
                    SRC,
                    grid,
                    antialiasing=ReciprocalCellFilter(),
                    antialiasing_matrix=matrix,
                )
