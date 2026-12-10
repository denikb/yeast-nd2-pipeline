"""Tests for z-projection and the classical watershed segmentation.
Cellpose itself is not unit-tested here (it is a trained network); it is
checked on real images with preview_segmentation.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import io_nd2  # noqa: E402
import samples  # noqa: E402
import segment  # noqa: E402

CFG = samples.load_config(ROOT / "config.yaml")


def test_project_z_by_hand():
    s = np.array([[[1, 2], [3, 4]],
                  [[10, 0], [0, 65535]]], dtype=np.uint16)
    assert np.array_equal(io_nd2.project_z(s, "max"), [[10, 2], [3, 65535]])
    # sum must not overflow uint16: 4 + 65535 = 65539
    assert np.array_equal(io_nd2.project_z(s, "sum"), [[11, 2], [3, 65539]])
    assert np.allclose(io_nd2.project_z(s, "mean"), [[5.5, 1], [1.5, 32769.5]])
    with pytest.raises(ValueError):
        io_nd2.project_z(s, "median")


def test_single_plane_projection_is_identity():
    s = np.arange(12, dtype=np.uint16).reshape(1, 3, 4)
    for m in io_nd2.PROJECTIONS:
        assert np.array_equal(io_nd2.project_z(s, m), s[0])


def test_um_to_px():
    assert segment.um_to_px(4.5, 0.1083333) == pytest.approx(41.54, abs=0.01)
    with pytest.raises(ValueError):
        segment.um_to_px(4.5, 0)


def _fake_brightfield(centres, radius_px, shape=(200, 200), seed=0):
    """Flat grey background, cells = disks with a dark wall and textured interior."""
    rng = np.random.default_rng(seed)
    img = 1000 + rng.normal(0, 2, shape)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    for cy, cx in centres:
        r = np.hypot(yy - cy, xx - cx)
        img[r < radius_px] += rng.normal(0, 60, shape)[r < radius_px]
        img[(r > radius_px - 3) & (r < radius_px)] -= 400
    return img


def test_watershed_counts_separate_and_touching_cells():
    pixel_um = 0.108
    radius_px = 20  # ≈ 4.3 µm diameter yeast
    centres = [(50, 50), (50, 150), (150, 80), (150, 118)]  # last two touch
    img = _fake_brightfield(centres, radius_px)
    cfg = {**CFG, "segmentation": {**CFG["segmentation"], "method": "watershed"}}
    labels, info = segment.segment_cells(img, pixel_um, cfg)
    assert info["method"] == "watershed"
    assert labels.max() == 4
    # each true centre falls in a different label
    hits = {int(labels[c]) for c in centres}
    assert 0 not in hits and len(hits) == 4
    # area of an isolated cell within 25% of the disk area
    a = (labels == labels[50, 50]).sum()
    assert a == pytest.approx(np.pi * radius_px ** 2, rel=0.25)


# ---------------- nuclear segmentation (reporter_threshold) ---------------- #
PX = 0.108


def _cell(shape=(80, 80), r_cell=20):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    r = np.hypot(yy - 40, xx - 40)
    return (r < r_cell).astype(np.int32), r


def test_nucleus_recovered_in_nuclear_cell():
    labels, r = _cell()
    img = np.where(labels > 0, 200.0, 100.0)
    img[r < 7] = 1000.0                       # bright nucleus, radius 7 px
    out, info = segment.segment_nuclei(labels, {"green": img}, PX, CFG)
    nuc, df = out["green"]
    assert info["nuc_method"] == "reporter_threshold" and info["nuc_circular"] is True
    assert "CIRCULAR" in info["nuc_warning"]
    assert set(np.unique(nuc)) == {0, 1}       # same id as the cell
    assert df.loc[0, "nuc_area_px"] == pytest.approx(np.pi * 7 ** 2, rel=0.2)
    assert not df.loc[0, "flag_nuc_fail"] and not df.loc[0, "flag_nuc_capped"]
    assert df.loc[0, "nuc_contrast"] > 3


def test_membrane_signal_cannot_become_nucleus():
    labels, r = _cell()
    img = np.where(labels > 0, 150.0, 100.0)
    img[(r > 17) & (r < 20)] = 2000.0          # PDR5-like rim
    img[(r > 9) & (r < 12)] += 5               # faint interior structure
    nuc, _ = segment.segment_nuclei(labels, {"green": img}, PX, CFG)[0]["green"]
    assert not (nuc[(r > 17) & (r < 20)] > 0).any()


def test_uniform_cell_is_capped():
    labels, _ = _cell(shape=(120, 120), r_cell=30)   # ~33 µm² cell, interior >> cap
    labels = np.roll(labels, (20, 20), axis=(0, 1))
    rng = np.random.default_rng(1)
    img = np.where(labels > 0, 500.0, 100.0) + rng.normal(0, 3, labels.shape)
    nuc, df = segment.segment_nuclei(labels, {"red": img}, PX, CFG)[0]["red"]
    cap_px = df.loc[0, "nuc_cap_px"]
    # a "nucleus" is still carved out of noise — that IS the circularity —
    # but it may not exceed the cap, and the cell is flagged
    assert df.loc[0, "flag_nuc_capped"]
    assert df.loc[0, "nuc_area_px"] <= cap_px
    assert df.loc[0, "nuc_contrast"] == pytest.approx(1.0, abs=0.05)


def test_real_sized_nucleus_not_capped_but_oversized_one_is():
    # 4 µm² nucleus (below the 5 µm² cap) is left alone
    labels, r = _cell(shape=(120, 120), r_cell=30)
    img = np.where(labels > 0, 200.0, 100.0)
    r_small = np.sqrt(4.0 / np.pi) / PX
    img[r < r_small] = 1000.0
    df = segment.segment_nuclei(labels, {"green": img}, PX, CFG)[0]["green"][1]
    assert not df.loc[0, "flag_nuc_capped"]
    assert df.loc[0, "nuc_area_um2"] == pytest.approx(4.0, rel=0.15)
    # cap for this 33 µm² cell is ~7 µm²; a 10 µm² bright blob is cut down and flagged
    cap_um2 = df.loc[0, "nuc_cap_px"] * PX ** 2
    assert 6.5 < cap_um2 < 7.5
    img2 = np.where(labels > 0, 200.0, 100.0) + (30 - r).clip(0)   # peak in the centre
    img2[r < np.sqrt(10.0 / np.pi) / PX] += 800
    df2 = segment.segment_nuclei(labels, {"green": img2}, PX, CFG)[0]["green"][1]
    assert df2.loc[0, "flag_nuc_capped"]
    assert df2.loc[0, "nuc_area_um2"] <= cap_um2 + 0.05


def test_nuclear_cap_by_hand():
    # cell radius 30 px, ratio 0.08 -> nucleus radius 30*0.08^(1/3)=12.93 px, +1 px margin
    area = int(np.pi * 30 ** 2)
    assert segment.nuclear_cap_px(area, 0.08 ** (1 / 3), 1.0) == pytest.approx(np.pi * 13.93 ** 2, rel=0.01)


def test_two_cells_keep_their_own_ids():
    labels = np.zeros((80, 160), np.int32)
    yy, xx = np.mgrid[:80, :160]
    labels[np.hypot(yy - 40, xx - 40) < 20] = 1
    labels[np.hypot(yy - 40, xx - 120) < 20] = 2
    img = np.where(labels > 0, 200.0, 100.0)
    img[np.hypot(yy - 40, xx - 40) < 6] = 900
    img[np.hypot(yy - 40, xx - 120) < 6] = 900
    nuc, df = segment.segment_nuclei(labels, {"green": img}, PX, CFG)[0]["green"]
    assert set(np.unique(nuc)) == {0, 1, 2}
    assert (nuc[labels == 0] == 0).all()
    assert list(df["cell_id"]) == [1, 2]


def test_unknown_method_rejected():
    cfg = {**CFG, "segmentation": {**CFG["segmentation"], "method": "magic"}}
    with pytest.raises(ValueError, match="not in"):
        segment.segment_cells(np.zeros((10, 10)), 0.1, cfg)
