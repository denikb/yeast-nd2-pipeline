"""Tests for the pure parsing helpers in io_nd2 (no ND2 file needed)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import io_nd2  # noqa: E402

# Shaped like an NIS-Elements 'description' block.
DESCRIPTION = (
    "Metadata:\r\nCamera Name: Andor Zyla\r\nNumber of Picture Planes: 3\r\n"
    "Plane #1:\r\n Name: BF\r\n Component Count: 1\r\n Modality: Brightfield\r\n"
    " Camera Settings:   Exposure: 20 ms\r\n  Binning: 1x1\r\n  Conversion Gain: Gain 1\r\n"
    "Plane #2:\r\n Name: GFP\r\n Camera Settings:   Exposure: 0.2 s\r\n"
    "  Conversion Gain: Gain 4\r\n  Analog Gain: 2x\r\n"
    "Plane #3:\r\n Name: mScarlet\r\n Camera Settings:   Exposure: 500 µs\r\n"
)


def test_split_plane_blocks():
    blocks = io_nd2.split_plane_blocks(DESCRIPTION)
    assert sorted(blocks) == [1, 2, 3]
    assert "Name: GFP" in blocks[2]


@pytest.mark.parametrize("block,expected", [
    ("Exposure: 20 ms", 20.0),
    ("Exposure: 0.2 s", 200.0),
    ("Exposure: 500 µs", 0.5),
    ("Exposure Time: 100 msec", 100.0),
    ("no exposure here", None),
])
def test_parse_exposure_ms(block, expected):
    got = io_nd2.parse_exposure_ms(block)
    assert got == (pytest.approx(expected) if expected is not None else None)


def test_gain_fields_and_canonical():
    blk = io_nd2.split_plane_blocks(DESCRIPTION)[2]
    g = io_nd2.parse_gain_fields(blk)
    assert g == {"Conversion Gain": "Gain 4", "Analog Gain": "2x"}
    # canonical string is order-independent
    assert io_nd2.canonical_gain(g) == "Analog Gain=2x; Conversion Gain=Gain 4"
    assert io_nd2.canonical_gain({}) is None


def test_channel_settings_match_by_name_not_index():
    # Channel 'GFP' stored at index 0 must still pick up plane #2 (by name).
    exp, gains, src = io_nd2._channel_settings_from_text(
        {"description": DESCRIPTION}, ch_index=0, ch_name="GFP", n_channels=3)
    assert exp == pytest.approx(200.0)
    assert "matched by name" in src


def test_jdn_to_iso():
    assert io_nd2.jdn_to_iso(2440587.5) == "1970-01-01T00:00:00"
    assert io_nd2.jdn_to_iso(2451545.0) == "2000-01-01T12:00:00"
    assert io_nd2.jdn_to_iso(0) is None


def test_token_match_bf_not_in_bfp():
    assert io_nd2._token_match("BF", "BF")
    assert io_nd2._token_match("BF", "100x BF")
    assert not io_nd2._token_match("BF", "TagBFP")
    assert not io_nd2._token_match("BF", "BFP10_60x")
    assert io_nd2._token_match("GFP", "mNG-GFP")
    # real channel names from the 2026-12-09 session
    assert io_nd2._token_match("GFP", "GFP10_60x")
    assert io_nd2._token_match("mCh", "mCh10_60x")
    assert io_nd2._token_match("Brightfield", "Brightfield_60x")


# Verbatim shape of a real plane block (Flash4.0 / Spectra light engine).
REAL_PLANE = (
    "Plane #1:\r\n\r\n Name: GFP10_60x\r\n\r\n Component Count: 1\r\n\r\n"
    " Modality: Widefield Fluorescence\r\n\r\n Camera Settings:   Exposure: 20 ms\r\n\r\n"
    "  Binning: 1x1\r\n\r\n  Scan Mode: Fast\r\n\r\n"
    " Microscope Settings:   Microscope: Ti Microscope\r\n\r\n"
    "  Nikon Ti, FilterChanger(Turret2): 4 (BP 525/50 ET_GFP)\r\n\r\n"
    "  Spectra/Aura, MultiLaser(Spectra):\r\n\r\n"
    "     Line:1; ExW:395; Power:100.0; Off\r\n\r\n"
    "     Line:3; ExW:470; Power:100.0; On\r\n\r\n"
)


def test_real_block_camera_light_filters():
    blk = io_nd2.split_plane_blocks(REAL_PLANE)[1]
    assert io_nd2.parse_exposure_ms(blk) == pytest.approx(20.0)
    assert io_nd2.parse_camera_settings(blk) == {"Binning": "1x1", "Scan Mode": "Fast"}
    assert io_nd2.parse_active_illumination(blk) == [(470.0, 100.0)]
    assert io_nd2.parse_filters(blk) == {"Turret2": "4 (BP 525/50 ET_GFP)"}


def _fake_meta(names_em_mod):
    chans = [io_nd2.ChannelInfo(index=i, name=n, emission_nm=em, excitation_nm=None,
                                modality=mod, exposure_ms=100.0, gain=None, gain_fields={},
                                settings_source="test", bits_significant=16,
                                bits_in_memory=16, saturation_value=65535)
             for i, (n, em, mod) in enumerate(names_em_mod)]
    return io_nd2.ND2Metadata(
        path="x", file_name="x.nd2", nd2_lib_version="t", file_format_version=None,
        sizes={}, dtype="uint16", n_positions=1, n_timepoints=1, n_z=1,
        n_channels=len(chans), pixel_size_x_um=0.1, pixel_size_y_um=0.1,
        pixel_size_calibrated=True, z_step_um=None, z_step_voxel_um=None,
        z_bottom_to_top=None, acquisition_timestamp=None, acquisition_date_text=None,
        camera_name=None, objective_name=None, objective_magnification=None,
        objective_na=None, immersion_refractive_index=None, position_names=[None],
        channels=chans)


RULES = {
    "brightfield": {"name_tokens": ["BF"], "modality": ["brightfield"]},
    "bfp": {"name_tokens": ["BFP"], "emission_nm": [430, 480]},
    "green": {"name_tokens": ["GFP"], "emission_nm": [500, 550]},
    "red": {"name_tokens": ["RFP"], "emission_nm": [570, 650]},
}


def test_assign_roles_independent_of_order():
    meta = _fake_meta([("RFP", 594, ["fluorescence"]), ("BF", None, ["brightfield"]),
                       ("TagBFP", 455, ["fluorescence"]), ("GFP", 520, ["fluorescence"])])
    io_nd2.assign_channel_roles(meta, RULES)
    assert [c.role for c in meta.channels] == ["red", "brightfield", "bfp", "green"]


def test_assign_roles_refuses_ambiguity():
    meta = _fake_meta([("GFP", 520, []), ("GFP2", 530, []), ("BF", None, ["brightfield"]),
                       ("BFP", 455, []), ("RFP", 600, [])])
    with pytest.raises(ValueError, match="role 'green' matches channels"):
        io_nd2.assign_channel_roles(meta, RULES)
