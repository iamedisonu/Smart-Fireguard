"""Stage 3: optional UCI Forest Fires CSV (meteo only — no perimeter claims)."""

from fireguard.data.uci import load_forest_fires, meteo_summary, project_root


def test_uci_sample_loads():
    path = project_root() / "data" / "samples" / "uci" / "forestfires.csv"
    df = load_forest_fires(path)
    assert len(df) == 517
    assert set(["temp", "RH", "wind", "rain"]).issubset(df.columns)


def test_uci_meteo_summary_ranges():
    summary = meteo_summary()
    assert summary["n_rows"] == 517
    assert "not claim" in summary["disclaimer"].lower() or "Do not claim" in summary["disclaimer"]
    assert summary["wind"]["p50"] == 4.0
    assert summary["wind"]["min"] >= 0
    assert summary["temp"]["p50"] > 0
