"""Loader tests use tiny fake files. They prove the code works on the layouts we EXPECT; only a real
export can prove it works on the real thing (see docs/data_download_guide.md)."""

import pandas as pd
import pytest

from ahis.asrs import loader

TWO_ROW = (
    "ACN,Time,Place,Place,Aircraft 1,Events,Assessments,Assessments,Person 1,Report 1\n"
    "ACN,Date,Locale Reference,State Reference,Flight Phase,Anomaly,Contributing Factors / Situations,Primary Problem,Human Factors,Narrative\n"
    '1001,201903,ORD.Airport,IL,Final Approach,"Deviation - Altitude Excursion From Assigned Altitude; Conflict Airborne Conflict","Weather; Human Factors",Weather,"Fatigue; Distraction",SYNTHETIC test narrative one.\n'
    "1002,201904.0,ZZZ.Airport,,Cruise,Ground Incursion Runway,Procedure,Procedure,,SYNTHETIC narrative two\n"
    "1003,2019,ORD.Airport,IL,Cruise,,,,,SYNTHETIC bad date\n"
    '1001,201903,ORD.Airport,IL,Final Approach,"Deviation - Altitude",Weather,Weather,Fatigue,SYNTHETIC duplicate acn\n'
)

FLAT = (
    "__ACN,Time__Date,Place__Locale_Reference,Aircraft_1__Flight_Phase,Events__Anomaly,"
    "Assessments__Contributing_Factors_/_Situations,Assessments__Primary_Problem,Person_1__Human_Factors,Report_1__Narrative\n"
    "2001,202001,JFK.Airport,Landing,Ground Excursion Runway,Airport,Airport,,SYNTHETIC flat header narrative\n"
)


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_parse_month_formats():
    assert loader.parse_month("201903") == "2019-03"
    assert loader.parse_month("201903.0") == "2019-03"
    assert loader.parse_month("2019-03") == "2019-03"
    assert loader.parse_month("2019-03-15") == "2019-03"
    assert loader.parse_month("2019") == ""
    assert loader.parse_month("") == ""
    assert loader.parse_month("201913") == ""       # month 13
    assert loader.parse_month("150001") == ""       # implausible year


def test_split_multi():
    assert loader.split_multi("Fatigue; Distraction ;") == ["Fatigue", "Distraction"]
    assert loader.split_multi("") == []


def test_two_row_header_standardizes(tmp_path):
    raw = loader.read_raw(write(tmp_path, "a.csv", TWO_ROW))
    assert "time__date" in raw.columns and "acn__acn" in raw.columns
    df = loader.standardize(raw)
    assert list(df["month"]) == ["2019-03", "2019-04", "", "2019-03"]
    assert list(df["airport_resolved"]) == [True, False, True, True]
    assert df.loc[0, "airport"] == "ORD"
    assert df.loc[0, "human_factors"] == ["Fatigue", "Distraction"]
    assert set(df.loc[0, "hazard_categories"]) == {"altitude_track_deviation", "airspace_atc_conflict"}
    assert df.loc[1, "hazard_categories"] == ["runway_ground_safety"]
    assert df.loc[0, "narrative"].startswith("SYNTHETIC")


def test_flattened_header_standardizes(tmp_path):
    df = loader.standardize(loader.read_raw(write(tmp_path, "b.csv", FLAT)))
    assert df.loc[0, "acn"] == "2001"
    assert df.loc[0, "month"] == "2020-01"
    assert df.loc[0, "hazard_categories"] == ["runway_ground_safety"]
    assert df.loc[0, "contributing_factors"] == ["Airport"]


def test_load_dir_dedupes_and_counts(tmp_path):
    write(tmp_path, "a.csv", TWO_ROW)
    df, stats = loader.load_dir(tmp_path)
    assert stats["duplicates_dropped"] == 1
    assert stats["rows_out"] == 3
    assert stats["missing_month"] == 1
    assert any("no parsable date" in w for w in stats["warnings"])


def test_export_cap_warning(tmp_path):
    write(tmp_path, "a.csv", TWO_ROW)
    _, stats = loader.load_dir(tmp_path, export_cap=4)
    assert any("export cap" in w for w in stats["warnings"])


def test_missing_required_column_gives_helpful_error(tmp_path):
    p = write(tmp_path, "c.csv", "Foo,Bar\n1,2\n")
    with pytest.raises(ValueError, match="required column"):
        loader.standardize(loader.read_raw(p))


def test_clean_roundtrip(tmp_path):
    df = loader.standardize(loader.read_raw(write(tmp_path, "a.csv", TWO_ROW)))
    out = tmp_path / "clean.csv"
    loader.write_clean(df, out)
    back = loader.read_clean(out)
    assert list(back["hazard_categories"][0]) == list(df["hazard_categories"][0])
    assert back["airport_resolved"].tolist() == df["airport_resolved"].tolist()


def test_value_counts_report_mentions_values(tmp_path):
    df = loader.standardize(loader.read_raw(write(tmp_path, "a.csv", TWO_ROW)))
    assert "Fatigue" in loader.value_counts_report(df)
