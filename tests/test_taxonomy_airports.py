from ahis.asrs import taxonomy
from ahis.data import airports


def test_taxonomy_labels_unique_and_nonempty():
    tax = taxonomy.load_taxonomy()
    for axis, spec in tax["axes"].items():
        labels = spec["labels"]
        assert labels, axis
        assert len(labels) == len(set(labels)), f"duplicate label in {axis}"


def test_hazard_patterns_nonempty():
    tax = taxonomy.load_taxonomy()
    assert len(tax["hazard_categories"]) >= 5
    for name, spec in tax["hazard_categories"].items():
        assert spec["match"], name
        assert all(taxonomy.normalize(p) for p in spec["match"]), name


def test_normalize_ignores_spacing_and_dashes():
    assert taxonomy.normalize("Deviation - Altitude") == taxonomy.normalize("Deviation–Altitude")
    assert taxonomy.normalize("Inflight Event / Encounter") == taxonomy.normalize("Inflight Event/Encounter")


def test_canonicalize_axes():
    assert taxonomy.canonicalize("anomaly", ["Deviation - Altitude Excursion From Assigned Altitude"]) == {"Deviation - Altitude"}
    assert taxonomy.canonicalize("anomaly", ["Deviation / Discrepancy - Procedural Clearance"]) == {"Deviation / Discrepancy - Procedural"}
    assert taxonomy.canonicalize("anomaly", ["Flight Deck/Cabin/Aircraft Event Other / Unknown"]) == {"Flight Deck/Cabin/Aircraft Event"}
    assert taxonomy.canonicalize("human_factor", ["Fatigue", "Human-Machine Interface", "nonsense"]) == {"Fatigue", "Human-Machine Interface"}
    assert taxonomy.canonicalize("contributing_factor", ["Procedure (inc. Airspace Authorization)"]) == {"Procedure (inc. Airspace Authorization)"}
    assert taxonomy.canonicalize("primary_problem", ["Human Factors"]) == {"Human Factors"}


def test_map_hazard_categories():
    m = taxonomy.map_hazard_categories
    assert m(["Inflight Event / Encounter Weather / Turbulence"]) == {"weather_turbulence"}
    assert m(["Ground Conflict, Critical"]) == {"runway_ground_safety"}
    assert m(["Deviation - Speed All Types", "ATC Issues All Types"]) == {"altitude_track_deviation", "airspace_atc_conflict"}
    assert m(["No Specific Anomaly Occurred All Types"]) == set()
    assert m([]) == set()


def test_parse_locale_and_resolution():
    assert airports.parse_locale("ORD.Airport") == ("ORD", "Airport")
    assert airports.parse_locale("zkc.artcc") == ("ZKC", "Artcc")
    assert airports.parse_locale("") == ("", "")
    assert airports.is_airport_resolved("ORD", "Airport")
    assert not airports.is_airport_resolved("ZZZ", "Airport")
    assert not airports.is_airport_resolved("ZKC", "Artcc")
    assert not airports.is_airport_resolved("", "")


def test_icao_guess():
    assert airports.icao_guess("ORD") == "KORD"
    assert airports.icao_guess("HNL") == "PHNL"
    assert airports.icao_guess("KJFK") == "KJFK"
    assert airports.icao_guess("1B1") is None
    assert airports.is_us_state("il") and not airports.is_us_state("FO")
