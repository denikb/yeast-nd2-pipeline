"""Tests for samples.py — no real ND2 files needed (metadata reader is faked)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import samples  # noqa: E402

CFG = samples.load_config(ROOT / "config.yaml")
HEADER = ",".join(samples.SHEET_COLUMNS) + "\n"


def write_sheet(tmp_path, body):
    p = tmp_path / "s.csv"
    p.write_text(HEADER + body)
    return p


def fake_reader(names_by_file):
    def read(p):
        names = names_by_file[Path(p).name]
        return SimpleNamespace(position_names=names, n_positions=len(names),
                               acquisition_timestamp="t")
    return read


def test_real_sheet_is_valid():
    df = samples.load_sample_sheet(ROOT / "samples.csv", CFG)
    assert len(df) == 56
    # plate map: each group has 8 sample wells (constructs #1-#4, clones 1-2) in columns 1-6
    expected = {"G1": "A1 A2 A3 A4 A5 A6 B1 B2", "G2": "C1 C2 C3 C4 C5 C6 D1 D2",
                "G3": "E1 E2 E3 E4 E5 E6 F1 F2", "G4": "G1 G2 G3 G4 G5 G6 H1 H2"}
    smp = df[df.role == "sample"]
    for g, wells in expected.items():
        assert set(smp.loc[smp.group == g, "well"]) == set(wells.split()), g
    assert set(smp["group"]) == set(expected)
    assert (df.loc[df.col == 7, "role"] == "other").all()        # column 7 is not on the plate map
    assert set(df.loc[df.role == "background", "strain"]) == {"BY4741", "YDK901-1"}


@pytest.mark.parametrize("name,expected", [
    ("WellE01_Seq0028.nd2", {"well": "E1", "seq": 28}),
    ("WellH07_Seq0049.nd2", {"well": "H7", "seq": 49}),
    ("Dark-noise.nd2", None),
    ("E01.nd2", None),
])
def test_parse_filename(name, expected):
    assert samples.parse_filename(name, CFG) == expected


def test_parse_position_name():
    assert samples.parse_position_name("E01_0003", CFG) == {"well": "E1", "pos": 3}
    assert samples.parse_position_name(None, CFG) is None


def test_sheet_rejects_sample_without_clone(tmp_path):
    p = write_sheet(tmp_path, "E1,E,1,G3 #1-1,G3,synthetic,green,mNG,x,,sample,nucleus\n")
    with pytest.raises(samples.SampleSheetError, match="needs a clone"):
        samples.load_sample_sheet(p, CFG)


def test_sheet_rejects_unknown_role_and_duplicates(tmp_path):
    p = write_sheet(tmp_path,
                    "E1,E,1,a,G3,TEF,green,mNG,x,1,sampel,nucleus\n"
                    "E1,E,1,a,G3,TEF,green,mNG,x,1,sample,nucleus\n")
    with pytest.raises(samples.SampleSheetError) as e:
        samples.load_sample_sheet(p, CFG)
    assert "sampel" in str(e.value) and "duplicate wells" in str(e.value)


def test_sheet_rejects_well_rowcol_mismatch(tmp_path):
    p = write_sheet(tmp_path, "E2,E,1,a,G3,TEF,green,mNG,x,1,sample,nucleus\n")
    with pytest.raises(samples.SampleSheetError, match="!= row\\+col"):
        samples.load_sample_sheet(p, CFG)


SHEET_BODY = ("E1,E,1,G3 #1-1,G3,synthetic,green,mNG,x,1,sample,nucleus\n"
              "H3,H,3,BY4741,control,,none,,BY4741,,background,none\n"
              "A1,A,1,,,,,,,,other,\n")


def test_map_files_happy_path(tmp_path):
    sheet = samples.load_sample_sheet(write_sheet(tmp_path, SHEET_BODY), CFG)
    d = tmp_path / "nd2"; d.mkdir()
    for n in ["WellE01_Seq0028.nd2", "WellH03_Seq0053.nd2", "Dark-noise.nd2"]:
        (d / n).touch()
    reader = fake_reader({"WellE01_Seq0028.nd2": ["E01_0000", "E01_0001"],
                          "WellH03_Seq0053.nd2": ["H03_0000"]})
    img, notes = samples.map_files(d, sheet, CFG, read_meta=reader)
    assert len(img) == 3
    assert list(img.loc[img.well == "E1", "position_index"]) == [0, 1]
    assert img.loc[img.well == "E1", "clone"].iloc[0] == "1"   # sheet columns carried through
    assert any("Dark-noise" in n for n in notes)


def test_field_split():
    assert [samples.field_set(i, CFG) for i in range(5)] == \
        ["tuning", "tuning", "validation", "validation", "unassigned"]


def test_map_files_stops_on_internal_name_mismatch(tmp_path):
    sheet = samples.load_sample_sheet(write_sheet(tmp_path, SHEET_BODY), CFG)
    d = tmp_path / "nd2"; d.mkdir()
    for n in ["WellE01_Seq0028.nd2", "WellH03_Seq0053.nd2"]:
        (d / n).touch()
    reader = fake_reader({"WellE01_Seq0028.nd2": ["E02_0000"],   # wrong well inside
                          "WellH03_Seq0053.nd2": ["H03_0000"]})
    with pytest.raises(samples.FileMappingError, match="filename says E1"):
        samples.map_files(d, sheet, CFG, read_meta=reader)


def test_map_files_stops_on_missing_well_and_unknown_file(tmp_path):
    sheet = samples.load_sample_sheet(write_sheet(tmp_path, SHEET_BODY), CFG)
    d = tmp_path / "nd2"; d.mkdir()
    (d / "WellE01_Seq0028.nd2").touch()
    (d / "random.nd2").touch()
    reader = fake_reader({"WellE01_Seq0028.nd2": ["E01_0000"]})
    with pytest.raises(samples.FileMappingError) as e:
        samples.map_files(d, sheet, CFG, read_meta=reader)
    msg = str(e.value)
    assert "random.nd2" in msg and "well H3 (BY4741)" in msg


def _sheet_with(tmp_path, edits):
    real = pd.read_csv(ROOT / "samples.csv", dtype=str, keep_default_na=False)
    for well, values in edits.items():
        for k, v in values.items():
            real.loc[real["well"] == well, k] = v
    p = tmp_path / "s.csv"
    real.to_csv(p, index=False)
    return p


NEW_SAMPLE = {"strain": "G5 #1-1", "promoter": "pX", "reporter_channel": "green",
              "fluorophore": "mNG", "construct": "pX_green", "clone": "1", "role": "sample",
              "expected_localisation": "nucleus"}


def test_group_spelling_must_be_consistent(tmp_path):
    p = _sheet_with(tmp_path, {"A1": {**NEW_SAMPLE, "group": "G5"},
                               "A2": {**NEW_SAMPLE, "group": "Group 5", "clone": "2"}})
    with pytest.raises(samples.SampleSheetError, match="different ways"):
        samples.load_sample_sheet(p, CFG)


def test_sample_needs_group_and_promoter(tmp_path):
    p = _sheet_with(tmp_path, {"A1": {**NEW_SAMPLE, "group": "", "promoter": ""}})
    with pytest.raises(samples.SampleSheetError, match="needs a group"):
        samples.load_sample_sheet(p, CFG)


def test_group_wells(tmp_path):
    p = _sheet_with(tmp_path, {"A7": {**NEW_SAMPLE, "group": "G5"},
                               "B7": {**NEW_SAMPLE, "group": "G5", "clone": "2"}})
    sheet = samples.load_sample_sheet(p, CFG)
    assert samples.groups(sheet) == ["G1", "G2", "G3", "G4", "G5"]
    assert samples.group_wells(sheet, "G5", CFG, with_controls=False) == ["A7", "B7"]
    with_ctrl = samples.group_wells(sheet, "G5", CFG)
    assert {"A7", "B7", "H3", "H4", "D5", "B3"} <= set(with_ctrl)
    assert not {"E1", "F1", "A1"} & set(with_ctrl)          # other groups' samples not included
    with pytest.raises(samples.SampleSheetError, match="known"):
        samples.group_wells(sheet, "G9", CFG)
