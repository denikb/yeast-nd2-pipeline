"""
inspect_nd2.py — open one ND2 file and print its full metadata and data shape.

Usage
    python inspect_nd2.py path/to/file.nd2              # metadata + shape + per-channel pixel stats
    python inspect_nd2.py file.nd2 --raw                # also dump NIS-Elements free text + raw exposure/gain keys
    python inspect_nd2.py file.nd2 --no-pixels          # metadata only (fast, reads no image data)
    python inspect_nd2.py file.nd2 --json out.json      # also save metadata as JSON
    python inspect_nd2.py file.nd2 --config config.yaml # try channel-role assignment with these rules
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

import io_nd2


def _hr(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nd2_file", type=Path)
    ap.add_argument("--raw", action="store_true", help="dump free-text metadata and raw exposure/gain keys")
    ap.add_argument("--no-pixels", action="store_true", help="do not read image data")
    ap.add_argument("--position", type=int, default=0, help="stage position for pixel stats")
    ap.add_argument("--json", type=Path, help="write metadata JSON here")
    ap.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    a = ap.parse_args(argv)

    meta = io_nd2.read_metadata(a.nd2_file)

    _hr(f"FILE  {meta.file_name}")
    for k in ("path", "nd2_lib_version", "file_format_version", "acquisition_timestamp",
              "acquisition_date_text", "camera_name", "objective_name",
              "objective_magnification", "objective_na", "immersion_refractive_index"):
        print(f"  {k:28s} {getattr(meta, k)}")

    _hr("DIMENSIONS (storage order)")
    print("  sizes        ", meta.sizes)
    print("  dtype        ", meta.dtype)
    print(f"  positions={meta.n_positions}  timepoints={meta.n_timepoints}  "
          f"z-planes={meta.n_z}  channels={meta.n_channels}")
    print("  position names", meta.position_names)

    _hr("SPATIAL CALIBRATION")
    print(f"  pixel size x / y (µm)   {meta.pixel_size_x_um} / {meta.pixel_size_y_um}"
          f"   calibrated={meta.pixel_size_calibrated}")
    print(f"  z-step from Z-loop (µm) {meta.z_step_um}   bottom→top={meta.z_bottom_to_top}")
    print(f"  z voxel calibration (µm){meta.z_step_voxel_um}")

    _hr("CHANNELS (index = position on the C axis, as stored in the file)")
    hdr = f"  {'idx':>3} {'name':18s} {'ex nm':>6} {'em nm':>6} {'exp ms':>8} {'bits':>9} {'sat.val':>7}  modality / gain / source"
    print(hdr)
    for c in meta.channels:
        print(f"  {c.index:>3} {c.name[:18]:18s} {str(c.excitation_nm):>6} {str(c.emission_nm):>6} "
              f"{str(c.exposure_ms):>8} {f'{c.bits_significant}/{c.bits_in_memory}':>9} "
              f"{str(c.saturation_value):>7}  {c.modality}")
        print(f"  {'':>3} gain: {c.gain}   camera: {c.camera_settings_str}")
        print(f"  {'':>3} light ON: {c.illumination}   filters: {c.filters}")
        print(f"  {'':>3} parsed from: {c.settings_source}")
        print(f"  {'':>3} exposure-guard key: {c.exposure_group}")

    if a.config and a.config.exists():
        _hr(f"CHANNEL ROLES (rules from {a.config.name})")
        rules = yaml.safe_load(a.config.read_text())["channel_roles"]
        try:
            io_nd2.assign_channel_roles(meta, rules)
            for c in meta.channels:
                print(f"  [{c.index}] {c.name!r:20s} -> {c.role}")
        except ValueError as e:
            print("  !! ROLE ASSIGNMENT FAILED — edit channel_roles in config.yaml")
            print("  " + str(e).replace("\n", "\n  "))

    _hr("WARNINGS")
    print("\n".join(f"  - {w}" for w in meta.warnings) or "  none")

    if not a.no_pixels:
        _hr(f"PIXEL DATA  position {a.position}  (canonical order Z, C, Y, X)")
        arr = io_nd2.read_position(a.nd2_file, position=a.position)
        print("  array shape ", arr.shape, " dtype", arr.dtype)
        for c in meta.channels:
            plane = arr[:, c.index]
            sat = c.saturation_value
            n_sat = int((plane >= sat).sum()) if sat is not None else None
            print(f"  [{c.index}] {c.name[:18]:18s} min={plane.min():6d} "
                  f"median={np.median(plane):8.1f} max={plane.max():6d} "
                  f"pixels>=sat({sat})={n_sat}")
            if sat is not None and plane.max() > sat:
                print(f"      !! max exceeds 2^{c.bits_significant}-1 — bit depth in metadata "
                      "looks wrong; saturation guard would be invalid.")

    if a.raw:
        _hr("RAW text_info (verbatim NIS-Elements text)")
        for k, v in io_nd2.read_raw_text(a.nd2_file).items():
            print(f"--- {k} ---\n{v}\n")
        _hr("RAW unstructured metadata keys matching exposure|gain")
        for p, v in io_nd2.find_raw_settings(a.nd2_file):
            print(f"  {p} = {v!r}")

    if a.json:
        a.json.write_text(json.dumps(meta.to_dict(), indent=2, default=str))
        print(f"\nmetadata written to {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
