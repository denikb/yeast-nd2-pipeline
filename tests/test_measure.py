"""measure.py tests on tiny arrays where every answer is worked out by hand."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import measure  # noqa: E402

# 7 x 7 field, three cells of 4 pixels each:
#   cell 1 rows 1-2, cols 1-2      (interior)
#   cell 2 rows 1-2, cols 4-5      (interior)
#   cell 3 rows 5-6, cols 0-1      (touches bottom and left border)
LABELS = np.zeros((7, 7), dtype=np.int32)
LABELS[1:3, 1:3] = 1
LABELS[1:3, 4:6] = 2
LABELS[5:7, 0:2] = 3

GREEN = np.zeros((7, 7))
GREEN[1:3, 1:3] = [[1, 2], [3, 4]]      # cell 1: sum 10, mean 2.5
GREEN[1:3, 4:6] = 5                     # cell 2: sum 20, mean 5
GREEN[5:7, 0:2] = 10                    # cell 3: sum 40, mean 10
GREEN[0, 6] = 999                       # background pixel: must not count anywhere

BFP = np.zeros((7, 7))
BFP[LABELS > 0] = 2.0                   # every cell: bfp mean 2

NUC = np.zeros((7, 7), dtype=np.int32)
NUC[2, 2] = 1                           # cell 1 nucleus = the pixel with value 4
NUC[1:3, 4] = 2                         # cell 2 nucleus = 2 pixels of value 5

SAT = np.zeros((7, 7), dtype=bool)
SAT[1, 5] = True                        # one saturated pixel in cell 2
SAT[0, 0] = True                        # saturated background pixel: not in any cell

PX = 0.5                                # µm -> 1 pixel = 0.25 µm²


def _df():
    return measure.measure_field(LABELS, {"green": GREEN, "bfp": BFP},
                                 {"green": NUC}, {"green": SAT}, PX).set_index("cell_id")


def test_area_and_centroid():
    df = _df()
    assert list(df["cell_area_px"]) == [4, 4, 4]
    assert list(df["cell_area_um2"]) == [1.0, 1.0, 1.0]
    assert (df.loc[1, "centroid_y"], df.loc[1, "centroid_x"]) == (1.5, 1.5)


def test_integrated_and_mean():
    df = _df()
    assert list(df["green_integrated"]) == [10, 20, 40]
    assert list(df["green_mean"]) == [2.5, 5, 10]
    assert list(df["bfp_mean"]) == [2, 2, 2]


def test_nuclear_values():
    df = _df()
    assert df.loc[1, "green_nuc_integrated"] == 4
    assert df.loc[1, "green_nuc_fraction"] == pytest.approx(0.4)
    assert df.loc[2, "green_nuc_integrated"] == 10
    assert df.loc[2, "green_nuc_fraction"] == pytest.approx(0.5)
    assert df.loc[2, "green_nuc_area_um2"] == pytest.approx(0.5)
    assert df.loc[2, "green_nuc_mean"] == 5
    # cell 3 has no nucleus: zero nuclear signal, NaN nuclear mean
    assert df.loc[3, "green_nuc_fraction"] == 0
    assert np.isnan(df.loc[3, "green_nuc_mean"])


def test_saturation_and_border():
    df = _df()
    assert list(df["green_n_sat_px"]) == [0, 1, 0]
    assert list(df["touches_border"]) == [False, False, True]


def test_nuc_fraction_nan_when_total_not_positive():
    g = GREEN.copy()
    g[1:3, 1:3] = [[-1, -1], [1, 1]]    # background-corrected cell can sum to 0
    df = measure.measure_field(LABELS, {"green": g}, {"green": NUC}, {}, PX).set_index("cell_id")
    assert np.isnan(df.loc[1, "green_nuc_fraction"])


def test_missing_label_ids_are_skipped():
    lab = LABELS.copy()
    lab[lab == 2] = 0                   # id 2 absent
    df = measure.measure_field(lab, {"green": GREEN}, {}, {}, PX)
    assert list(df["cell_id"]) == [1, 3]


def test_nucleus_outside_its_cell_is_rejected():
    bad = NUC.copy()
    bad[0, 0] = 1                       # background pixel labelled as nucleus 1
    with pytest.raises(ValueError, match="outside"):
        measure.measure_field(LABELS, {"green": GREEN}, {"green": bad}, {}, PX)


def test_saturation_mask_any_plane():
    stack = np.array([[[0, 65535]], [[65535, 10]], [[5, 5]]], dtype=np.uint16)  # (Z=3, 1, 2)
    assert measure.saturation_mask(stack, 65535).tolist() == [[True, True]]
    assert measure.saturation_mask(stack, 65536).tolist() == [[False, False]]


def test_bfp_normalise_values_and_refusal():
    df = pd.DataFrame({"green_mean": [10.0, 4.0, 1.0], "red_mean": [2.0, 2.0, 2.0],
                       "bfp_mean": [5.0, 2.0, 0.0]})
    out = measure.bfp_normalise(df, "sample")
    assert out["green_bfp_ratio"].tolist()[:2] == [2.0, 2.0]
    assert np.isnan(out["green_bfp_ratio"].iloc[2])          # no BFP signal -> NaN
    for role in ("intensity_reference", "localisation_reference", "background", "other"):
        with pytest.raises(measure.BFPNormalisationError, match="only role 'sample'"):
            measure.bfp_normalise(df, role)
