"""
io_nd2.py — reading Nikon ND2 files and extracting acquisition metadata explicitly.

Responsibilities of this module (and nothing else):
  * open an ND2 file with the `nd2` package,
  * pull out every acquisition parameter the downstream pipeline depends on
    (pixel size, channel names, exposure and gain per channel, z-step, number
    of z-planes, bit depth, acquisition timestamp, stage positions),
  * assign biological roles (brightfield / bfp / green / red) to channel
    indices FROM METADATA, never from an assumed channel order,
  * return pixel data for one stage position in a fixed axis order (Z, C, Y, X).

Design rules
  * Nothing is guessed. If a value cannot be found in the file it is stored as
    None and a human-readable warning is appended to `ND2Metadata.warnings`.
    The pipeline later refuses to compare intensities whose exposure/gain is
    unknown, so a missing value can never be silently treated as "equal".
  * Exposure and gain are NOT exposed as structured fields by the nd2 library;
    NIS-Elements writes them into free-text blocks (`text_info`). We parse
    those blocks and record WHERE each value came from (`settings_source`),
    so you can audit it against the raw text with `inspect_nd2.py --raw`.
  * No numeric thresholds live here. Channel-role matching rules come from the
    YAML config and are passed in by the caller.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nd2
import numpy as np

# Canonical axis order returned by read_position().
CANONICAL_AXES = ("Z", "C", "Y", "X")

# Julian Day Number of the Unix epoch (1970-01-01T00:00:00). This is a
# calendar definition, not a tunable parameter.
_JDN_UNIX_EPOCH = 2440587.5
_SECONDS_PER_DAY = 86400.0

# Unit conversions to milliseconds (definitions, not tunables).
_TO_MS = {"ms": 1.0, "msec": 1.0, "s": 1000.0, "sec": 1000.0,
          "us": 1e-3, "µs": 1e-3, "μs": 1e-3}


# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #
@dataclass
class ChannelInfo:
    index: int                       # position of this channel along the C axis
    name: str                        # optical configuration name set in NIS-Elements
    emission_nm: float | None
    excitation_nm: float | None
    modality: list[str]              # e.g. ['fluorescence', 'wideField'] or ['brightfield']
    exposure_ms: float | None
    gain: str | None                 # canonical gain string (all gain-like fields joined)
    gain_fields: dict[str, str]      # raw gain-like fields as written by NIS-Elements
    settings_source: str             # where exposure/gain were parsed from
    bits_significant: int | None     # camera bit depth actually used
    bits_in_memory: int | None       # container bit depth (e.g. 16 for uint16)
    saturation_value: int | None     # 2**bits_significant - 1  (camera max)
    # Every other camera setting in the plane's 'Camera Settings' section
    # (e.g. Binning, Scan Mode). Binning changes signal per pixel ~4x for 2x2,
    # so these belong in the comparability key just like gain.
    camera_settings: dict[str, str] = field(default_factory=dict)
    # Light-source lines switched ON for this channel, e.g. 'ExW470nm@100.0%'.
    # Excitation power scales signal as directly as exposure does.
    illumination: str | None = None
    filters: dict[str, str] = field(default_factory=dict)   # filter turret positions
    role: str | None = None          # brightfield / bfp / green / red (assigned later)

    @property
    def camera_settings_str(self) -> str | None:
        return canonical_gain(self.camera_settings)

    @property
    def exposure_group(self) -> tuple[str, float | None, str | None, str | None]:
        """Key used by the exposure guard. The brief asks for (channel,
        exposure, gain); gain is contained in camera_settings, and we add the
        excitation line/power because it changes signal just as much.
        Two images are comparable only if this whole tuple is identical."""
        return (self.name, self.exposure_ms, self.camera_settings_str, self.illumination)


@dataclass
class ND2Metadata:
    path: str
    file_name: str
    nd2_lib_version: str
    file_format_version: str | None
    sizes: dict[str, int]            # storage order, e.g. {'P':3,'Z':11,'C':4,'Y':2048,'X':2048}
    dtype: str
    n_positions: int
    n_timepoints: int
    n_z: int
    n_channels: int
    pixel_size_x_um: float | None
    pixel_size_y_um: float | None
    pixel_size_calibrated: bool | None
    z_step_um: float | None          # from the Z-stack loop definition
    z_step_voxel_um: float | None    # from the voxel calibration (should agree)
    z_bottom_to_top: bool | None
    acquisition_timestamp: str | None  # ISO 8601 from first frame's Julian day
    acquisition_date_text: str | None  # NIS-Elements 'date' text field
    camera_name: str | None
    objective_name: str | None
    objective_magnification: float | None
    objective_na: float | None
    immersion_refractive_index: float | None
    position_names: list[str | None]
    channels: list[ChannelInfo]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        for ch, ch_obj in zip(d["channels"], self.channels):
            ch["exposure_group"] = list(ch_obj.exposure_group)
        return d

    def channel(self, role: str) -> ChannelInfo:
        hits = [c for c in self.channels if c.role == role]
        if len(hits) != 1:
            raise KeyError(f"{self.file_name}: role {role!r} assigned to "
                           f"{len(hits)} channels (need exactly 1). "
                           f"Run assign_channel_roles() first.")
        return hits[0]


# --------------------------------------------------------------------------- #
# Small pure helpers (unit-tested)
# --------------------------------------------------------------------------- #
def jdn_to_iso(jdn: float | None) -> str | None:
    """Convert a Julian Day Number to ISO-8601. NIS-Elements stores the
    timestamp without a time zone, so none is attached here."""
    if jdn is None or not np.isfinite(jdn) or jdn <= 0:
        return None
    seconds = (jdn - _JDN_UNIX_EPOCH) * _SECONDS_PER_DAY
    t = _dt.datetime(1970, 1, 1) + _dt.timedelta(seconds=seconds)
    return t.isoformat(timespec="seconds")


# 'Plane #N:' in text_info.description, 'Sample N:' in text_info.capturing.
_PLANE_SPLIT = re.compile(r"(?:Plane\s*#|Sample)\s*(\d+)\s*:", re.I)
_CAM_SECTION_RE = re.compile(r"Camera Settings\s*:(.*?)(?=Microscope Settings\s*:|\Z)", re.I | re.S)
_KV_RE = re.compile(r"^[ \t]*([^:\r\n]+?)[ \t]*:[ \t]*([^\r\n]*?)[ \t]*\r?$", re.M)
_LIGHT_RE = re.compile(
    r"Line\s*:\s*(\d+)\s*;\s*ExW\s*:\s*([0-9.]+)\s*;\s*Power\s*:\s*([0-9.]+)\s*;\s*(On|Off)", re.I)
_FILTER_RE = re.compile(r"FilterChanger\(([^)]+)\)\s*:\s*([^\r\n]+?)[ \t]*\r?$", re.M)
_NAME_RE = re.compile(r"^\s*Name\s*:\s*(.+?)\s*$", re.M)
_EXPOSURE_RE = re.compile(
    r"Exposure(?:\s*Time)?\s*:\s*([0-9]*\.?[0-9]+)\s*(ms|msec|sec|s|us|µs|μs)(?![A-Za-z])",
    re.I)
_GAIN_RE = re.compile(
    r"^[ \t]*([^:\r\n]*?(?:Gain|Multiplier)[^:\r\n]*?)[ \t]*:[ \t]*([^\r\n]+?)[ \t]*\r?$",
    re.I | re.M)
_CAMERA_RE = re.compile(r"Camera\s*Name\s*:\s*(.+?)\s*$", re.I | re.M)


def split_plane_blocks(text: str) -> dict[int, str]:
    """Split an NIS-Elements description into {plane_number(1-based): text}."""
    parts = _PLANE_SPLIT.split(text or "")
    return {int(parts[i]): parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def parse_exposure_ms(block: str) -> float | None:
    """First 'Exposure: <value> <unit>' in a text block, converted to ms."""
    m = _EXPOSURE_RE.search(block or "")
    if not m:
        return None
    unit = m.group(2).lower().replace("μ", "µ")
    return float(m.group(1)) * _TO_MS[unit]


def parse_gain_fields(block: str) -> dict[str, str]:
    """All 'something Gain/Multiplier: value' lines in a text block.
    Kept as raw strings: camera vendors use incompatible gain conventions
    (analogue gain, EM multiplier, conversion gain mode), so we never coerce
    them to a number — they only need to be *identical* to be comparable."""
    out: dict[str, str] = {}
    for m in _GAIN_RE.finditer(block or ""):
        key = re.sub(r"\s+", " ", m.group(1)).strip()
        # A key line like 'Camera Settings:   Exposure: ...' is not a gain line.
        if key:
            out[key] = m.group(2).strip()
    return out


def canonical_gain(fields: dict[str, str]) -> str | None:
    if not fields:
        return None
    return "; ".join(f"{k}={v}" for k, v in sorted(fields.items()))


def parse_camera_settings(block: str) -> dict[str, str]:
    """All key: value pairs in the 'Camera Settings' section except exposure
    (which is stored separately as a number)."""
    m = _CAM_SECTION_RE.search(block or "")
    if not m:
        return {}
    out = {}
    for kv in _KV_RE.finditer(m.group(1)):
        k = re.sub(r"\s+", " ", kv.group(1)).strip()
        if k and not re.search(r"exposure", k, re.I):
            out[k] = kv.group(2).strip()
    return out


def parse_active_illumination(block: str) -> list[tuple[float, float]]:
    """(excitation nm, power %) of every light-source line switched On."""
    return [(float(m.group(2)), float(m.group(3)))
            for m in _LIGHT_RE.finditer(block or "") if m.group(4).lower() == "on"]


def parse_filters(block: str) -> dict[str, str]:
    return {m.group(1).strip(): m.group(2).strip() for m in _FILTER_RE.finditer(block or "")}


def _token_match(keyword: str, name: str) -> bool:
    """Case-insensitive match where the keyword is not glued to other LETTERS.
    Digits/underscores may follow, so 'GFP' matches 'GFP10_60x', but 'BF'
    does not match 'TagBFP' or 'BFP10_60x'."""
    pat = rf"(?<![A-Za-z]){re.escape(keyword)}(?![A-Za-z])"
    return re.search(pat, name, re.I) is not None


# --------------------------------------------------------------------------- #
# Metadata extraction
# --------------------------------------------------------------------------- #
def _channel_settings_from_text(text_info: dict[str, str], ch_index: int,
                                ch_name: str, n_channels: int
                                ) -> tuple[float | None, dict[str, str], str]:
    """Find exposure and gain for one channel in the free-text metadata.
    Returns (exposure_ms, gain_fields, source)."""
    blk, src = _find_plane_block(text_info, ch_index, ch_name, n_channels)
    if blk is None:
        return None, {}, src
    return parse_exposure_ms(blk), parse_gain_fields(blk), src


def _find_plane_block(text_info: dict[str, str], ch_index: int,
                      ch_name: str, n_channels: int) -> tuple[str | None, str]:
    """The free-text block describing one channel.
    Tries 'description' then 'capturing'; inside each, matches the plane block
    by channel NAME first, then by plane number. Returns the source used."""
    for key in ("description", "capturing"):
        text = text_info.get(key) or ""
        if not text:
            continue
        blocks = split_plane_blocks(text)
        chosen, how = None, None
        for num, blk in blocks.items():
            m = _NAME_RE.search(blk)
            if m and m.group(1).strip() == ch_name:
                chosen, how = blk, f"text_info.{key} plane #{num} (matched by name)"
                break
        if chosen is None and (ch_index + 1) in blocks:
            chosen = blocks[ch_index + 1]
            how = f"text_info.{key} plane #{ch_index + 1} (matched by index)"
        if chosen is None and not blocks and n_channels == 1:
            chosen, how = text, f"text_info.{key} (single channel, whole text)"
        if chosen is None:
            continue
        if parse_exposure_ms(chosen) is not None or parse_gain_fields(chosen):
            return chosen, how
    return None, "not found"


def _z_loop(f: nd2.ND2File):
    for loop in f.experiment or []:
        if getattr(loop, "type", None) == "ZStackLoop":
            return loop
    return None


def _xy_loop(f: nd2.ND2File):
    for loop in f.experiment or []:
        if getattr(loop, "type", None) == "XYPosLoop":
            return loop
    return None


def read_metadata(path: str | Path) -> ND2Metadata:
    path = Path(path)
    warnings: list[str] = []
    with nd2.ND2File(path) as f:
        if f.is_rgb:
            raise ValueError(f"{path.name}: RGB ND2 files are not supported "
                             "(expected one grey-scale component per channel).")
        sizes = {k: int(v) for k, v in f.sizes.items()}
        text_info = dict(f.text_info or {})
        md = f.metadata
        md_channels = list(md.channels or []) if md else []

        # ---- pixel size -------------------------------------------------- #
        vx = f.voxel_size()
        calibrated = None
        if md_channels:
            calibrated = bool(md_channels[0].volume.axesCalibrated[0])
            if not calibrated:
                warnings.append("Pixel size is NOT calibrated in this file; "
                                "areas in µm² would be meaningless.")

        # ---- z ----------------------------------------------------------- #
        zl = _z_loop(f)
        z_step = float(zl.parameters.stepUm) if zl is not None else None
        bottom_to_top = bool(zl.parameters.bottomToTop) if zl is not None else None
        n_z = sizes.get("Z", 1)
        if n_z > 1 and z_step is not None and vx.z and not np.isclose(z_step, vx.z, rtol=1e-3):
            warnings.append(f"Z-loop step ({z_step} µm) differs from voxel "
                            f"calibration ({vx.z} µm).")
        if n_z > 1 and z_step is None:
            warnings.append("Z-stack present but no Z-loop step found in experiment.")

        # ---- positions --------------------------------------------------- #
        xyl = _xy_loop(f)
        n_pos = sizes.get("P", 1)
        pos_names: list[str | None] = [None] * n_pos
        if xyl is not None:
            pts = xyl.parameters.points
            pos_names = [(p.name or None) for p in pts][:n_pos]
            pos_names += [None] * (n_pos - len(pos_names))

        # ---- timestamp --------------------------------------------------- #
        ts = None
        try:
            fm = f.frame_metadata(0)
            ts = jdn_to_iso(fm.channels[0].time.absoluteJulianDayNumber)
        except Exception as e:  # noqa: BLE001 — record, don't hide
            warnings.append(f"Could not read frame timestamp: {e!r}")
        if ts is None:
            warnings.append("No acquisition timestamp in frame metadata.")

        # ---- camera / objective ------------------------------------------ #
        camera_name = None
        for key in ("description", "capturing"):
            m = _CAMERA_RE.search(text_info.get(key) or "")
            if m:
                camera_name = m.group(1)
                break
        mic = md_channels[0].microscope if md_channels else None

        # ---- channels ---------------------------------------------------- #
        channels: list[ChannelInfo] = []
        n_c = sizes.get("C", 1)
        for ch in md_channels:
            meta = ch.channel
            blk, src = _find_plane_block(text_info, meta.index, meta.name, n_c)
            blk = blk or ""
            exp = parse_exposure_ms(blk)
            cam = parse_camera_settings(blk)
            gains = {k: v for k, v in cam.items() if re.search(r"gain|multiplier", k, re.I)}
            lights = parse_active_illumination(blk)
            illum = ("; ".join(f"ExW{w:g}nm@{p:g}%" for w, p in lights)
                     if lights else None)
            bits_sig = ch.volume.bitsPerComponentSignificant
            bits_mem = ch.volume.bitsPerComponentInMemory
            sat = (2 ** int(bits_sig) - 1) if bits_sig else None
            modality = [str(x) for x in (ch.microscope.modalityFlags or [])]
            ex_nm = float(meta.excitationLambdaNm) if meta.excitationLambdaNm else None
            if ex_nm is None and len(lights) == 1:
                ex_nm = lights[0][0]   # from the active light-source line
            info = ChannelInfo(
                index=int(meta.index), name=str(meta.name),
                emission_nm=float(meta.emissionLambdaNm) if meta.emissionLambdaNm else None,
                excitation_nm=ex_nm,
                modality=modality, exposure_ms=exp, gain=canonical_gain(gains),
                gain_fields=gains, settings_source=src,
                bits_significant=int(bits_sig) if bits_sig else None,
                bits_in_memory=int(bits_mem) if bits_mem else None,
                saturation_value=sat, camera_settings=cam,
                illumination=illum, filters=parse_filters(blk))
            if exp is None:
                warnings.append(f"Channel {info.name!r}: exposure not found in metadata.")
            if not cam:
                warnings.append(f"Channel {info.name!r}: no camera settings found in metadata.")
            if len(lights) > 1:
                warnings.append(f"Channel {info.name!r}: {len(lights)} light-source lines "
                                "are ON at once.")
            if sat is None:
                warnings.append(f"Channel {info.name!r}: bit depth unknown; "
                                "saturation guard cannot run.")
            channels.append(info)
        if len(channels) != n_c:
            warnings.append(f"Metadata lists {len(channels)} channels but data has C={n_c}.")

        return ND2Metadata(
            path=str(path.resolve()), file_name=path.name,
            nd2_lib_version=nd2.__version__,
            file_format_version=".".join(map(str, f.version)) if f.version else None,
            sizes=sizes, dtype=str(f.dtype),
            n_positions=n_pos, n_timepoints=sizes.get("T", 1), n_z=n_z, n_channels=n_c,
            pixel_size_x_um=float(vx.x) if vx.x else None,
            pixel_size_y_um=float(vx.y) if vx.y else None,
            pixel_size_calibrated=calibrated,
            z_step_um=z_step, z_step_voxel_um=float(vx.z) if vx.z else None,
            z_bottom_to_top=bottom_to_top,
            acquisition_timestamp=ts, acquisition_date_text=text_info.get("date"),
            camera_name=camera_name,
            objective_name=getattr(mic, "objectiveName", None),
            objective_magnification=getattr(mic, "objectiveMagnification", None),
            objective_na=getattr(mic, "objectiveNumericalAperture", None),
            immersion_refractive_index=getattr(mic, "immersionRefractiveIndex", None),
            position_names=pos_names, channels=channels, warnings=warnings)


def read_raw_text(path: str | Path) -> dict[str, str]:
    """The free-text metadata blocks, verbatim — for auditing the parser."""
    with nd2.ND2File(path) as f:
        return dict(f.text_info or {})


def find_raw_settings(path: str | Path, pattern: str = r"exposure|gain") -> list[tuple[str, Any]]:
    """Walk the unstructured (raw) metadata tree and return every key path
    whose key matches `pattern`. Used to cross-check the text parser."""
    rx = re.compile(pattern, re.I)
    hits: list[tuple[str, Any]] = []

    def walk(obj: Any, trail: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                p = f"{trail}/{k}"
                if rx.search(str(k)) and not isinstance(v, (dict, list)):
                    hits.append((p, v))
                walk(v, p)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{trail}[{i}]")

    with nd2.ND2File(path) as f:
        try:
            walk(f.unstructured_metadata(), "")
        except Exception as e:  # noqa: BLE001
            hits.append(("<error>", repr(e)))
    return hits


# --------------------------------------------------------------------------- #
# Channel roles
# --------------------------------------------------------------------------- #
def assign_channel_roles(meta: ND2Metadata, rules: dict[str, dict[str, Any]]) -> ND2Metadata:
    """Assign roles to channels using rules from config, e.g.

        green: {name_tokens: [GFP, mNG], emission_nm: [500, 550], modality: []}

    A channel matches a role if ANY of: a name token matches, emission or
    excitation wavelength lies in its [lo, hi], or a modality flag matches.
    Every role must match exactly one channel and no channel may match two
    roles; otherwise this raises with the evidence so you can fix the config.
    Roles that match zero channels are allowed only if listed in
    rules[role]['optional'] == True (e.g. a file with no red channel)."""
    matches: dict[str, list[int]] = {}
    for role, r in rules.items():
        hits = []
        for c in meta.channels:
            by_name = any(_token_match(t, c.name) for t in r.get("name_tokens", []))
            rng = r.get("emission_nm")
            by_em = bool(rng and c.emission_nm is not None
                         and rng[0] <= c.emission_nm <= rng[1])
            rng = r.get("excitation_nm")
            by_em = by_em or bool(rng and c.excitation_nm is not None
                                  and rng[0] <= c.excitation_nm <= rng[1])
            by_mod = any(m.lower() == f.lower() for m in r.get("modality", [])
                         for f in c.modality)
            if by_name or by_em or by_mod:
                hits.append(c.index)
        matches[role] = hits

    problems = []
    for role, hits in matches.items():
        if len(hits) > 1:
            problems.append(f"role {role!r} matches channels {hits}")
        if not hits and not rules[role].get("optional", False):
            problems.append(f"role {role!r} matches no channel")
    claimed: dict[int, list[str]] = {}
    for role, hits in matches.items():
        for i in hits:
            claimed.setdefault(i, []).append(role)
    for i, roles in claimed.items():
        if len(roles) > 1:
            problems.append(f"channel {i} matches several roles {roles}")
    if problems:
        table = "\n".join(f"  [{c.index}] name={c.name!r} em={c.emission_nm} "
                          f"modality={c.modality}" for c in meta.channels)
        raise ValueError(f"{meta.file_name}: cannot assign channel roles unambiguously:\n  "
                         + "\n  ".join(problems) + f"\nChannels in file:\n{table}")
    for c in meta.channels:
        c.role = None
    for role, hits in matches.items():
        if hits:
            meta.channels[hits[0]].role = role
    return meta


# --------------------------------------------------------------------------- #
# Pixel data
# --------------------------------------------------------------------------- #
PROJECTIONS = ("max", "sum", "mean")


def project_z(stack_zyx: np.ndarray, method: str) -> np.ndarray:
    """Collapse the Z axis of a (Z, Y, X) array.
      max  — sharpest outlines, for segmentation
      sum  — preserves total collected signal, for intensity measurement
              (returned as float64 so uint16 sums cannot overflow)
      mean — sum / n_z
    The method name comes from config; there is no default here on purpose."""
    if stack_zyx.ndim != 3:
        raise ValueError(f"project_z expects (Z, Y, X), got shape {stack_zyx.shape}")
    if method == "max":
        return stack_zyx.max(axis=0).astype(np.float64)
    if method == "sum":
        return stack_zyx.sum(axis=0, dtype=np.float64)
    if method == "mean":
        return stack_zyx.mean(axis=0, dtype=np.float64)
    raise ValueError(f"unknown projection {method!r}; choose one of {PROJECTIONS}")


def read_position(path: str | Path, position: int = 0, timepoint: int = 0) -> np.ndarray:
    """Pixel data for one stage position / time point, shape (Z, C, Y, X).
    Axes absent from the file are inserted as length-1. Reads lazily so only
    this position is loaded into memory."""
    with nd2.ND2File(path) as f:
        sizes = dict(f.sizes)
        if "S" in sizes:
            raise ValueError("RGB component axis 'S' not supported.")
        unknown = set(sizes) - {"T", "P", "Z", "C", "Y", "X"}
        if unknown:
            raise ValueError(f"Unsupported ND2 axes {sorted(unknown)} in {Path(path).name}")
        if position >= sizes.get("P", 1) or timepoint >= sizes.get("T", 1):
            raise IndexError(f"position={position}/timepoint={timepoint} out of range "
                             f"for sizes {sizes}")
        darr = f.to_dask()
        idx, kept = [], []
        for ax in sizes:
            if ax == "P":
                idx.append(position)
            elif ax == "T":
                idx.append(timepoint)
            else:
                idx.append(slice(None))
                kept.append(ax)
        arr = np.asarray(darr[tuple(idx)].compute())
    for ax in CANONICAL_AXES:
        if ax not in kept:
            arr = arr[np.newaxis, ...]
            kept.insert(0, ax)
    return np.transpose(arr, [kept.index(ax) for ax in CANONICAL_AXES])
