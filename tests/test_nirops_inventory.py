"""Stage 3: NIROPS Area_Progression inventory + sample PNG checks."""

from pathlib import Path

import pytest

from fireguard.data.nirops import (
    build_inventory,
    inventory_summary,
    inventory_to_csv,
    list_pngs,
    parse_progression_filename,
    project_root,
    validate_png_file,
)

SAMPLES = project_root() / "data" / "samples" / "nirops"
RAW_ROOT = (
    project_root()
    / "data"
    / "raw"
    / "nirops"
    / "Area_Progression_TimeSeries"
    / "Area_Progression_TimeSeries"
)


def test_parse_progression_filename_ok():
    parsed = parse_progression_filename("CA-BTU-009205_Dixie_progression.png")
    assert parsed["parse_ok"] is True
    assert parsed["incident_code"] == "CA-BTU-009205"
    assert parsed["label"] == "Dixie"


def test_parse_progression_filename_complex_label():
    parsed = parse_progression_filename(
        "CA-KNF-006385_RiverComplex_Cronan_progression.png"
    )
    assert parsed["parse_ok"] is True
    assert parsed["incident_code"] == "CA-KNF-006385"
    assert parsed["label"] == "RiverComplex_Cronan"


@pytest.mark.parametrize(
    "name,code,label",
    [
        ("CA_SLU_009866_Pond_progression.png", "CA_SLU_009866", "Pond"),
        ("ID-NCF-000321b_WestFork_progression.png", "ID-NCF-000321b", "WestFork"),
        ("MT-NWS-00274L_GravelPit_progression.png", "MT-NWS-00274L", "GravelPit"),
        ("OR-731-S0314_TyeeComplex_progression.png", "OR-731-S0314", "TyeeComplex"),
    ],
)
def test_parse_odd_real_filenames(name, code, label):
    parsed = parse_progression_filename(name)
    assert parsed["parse_ok"] is True
    assert parsed["incident_code"] == code
    assert parsed["label"] == label


def test_parse_progression_filename_bad():
    parsed = parse_progression_filename("not_a_nirops_file.png")
    assert parsed["parse_ok"] is False
    assert parsed["incident_code"] is None


def test_sample_pngs_exist_and_valid():
    expected = [
        "CA-AEU-017769_Electra_progression.png",
        "CA-ANF-003687_Bobcat_progression.png",
        "CA-BTU-009205_Dixie_progression.png",
        "CA-ENF-024030_Caldor_progression.png",
        "CA-MNF-000753_AugustComplex_progression.png",
    ]
    assert SAMPLES.is_dir(), f"missing samples dir {SAMPLES}"
    for name in expected:
        path = SAMPLES / name
        check = validate_png_file(path)
        assert check["exists"], f"missing sample {name}"
        assert check["valid_png"], f"invalid PNG {name}: {check['error']}"
        assert check["size_bytes"] and check["size_bytes"] > 1000


@pytest.mark.skipif(not RAW_ROOT.is_dir(), reason="raw NIROPS extract not present")
def test_raw_inventory_counts_and_csv(tmp_path):
    pngs = list_pngs(RAW_ROOT)
    assert len(pngs) == 709

    rows = build_inventory(RAW_ROOT)
    summary = inventory_summary(rows)
    assert summary["total"] == 709
    assert summary["invalid_png"] == 0
    assert summary["parse_fail"] == 0
    assert summary["by_region"]["Calif_N"] == 74
    assert summary["by_region"]["Calif_S"] == 57

    out = inventory_to_csv(rows, out_path=tmp_path / "nirops_inventory.csv", root=RAW_ROOT)
    text = out.read_text(encoding="utf-8")
    assert "Dixie_progression.png" in text
    assert text.splitlines()[0].startswith("region,filename")


@pytest.mark.skipif(not RAW_ROOT.is_dir(), reason="raw NIROPS extract not present")
def test_processed_inventory_csv_matches_disk():
    processed = project_root() / "data" / "processed" / "nirops_inventory.csv"
    assert processed.is_file(), "run inventory build before tests (Stage 3 setup)"
    lines = processed.read_text(encoding="utf-8").strip().splitlines()
    # header + 709 rows
    assert len(lines) == 710
