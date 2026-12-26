"""Unit tests for deterministic NLP helper functions in ml/pipeline.py."""

from ml.pipeline import check_location_status, detect_language, extract_location_rules, score_priority_rules


def test_detect_language_english():
    assert detect_language("There is no public lighting on our street for three days.") == "en"


def test_detect_language_french():
    assert detect_language("Il n'y a plus de lumière dans la rue pour des jours.") == "fr"


def test_detect_language_arabic():
    assert detect_language("لا توجد إنارة عمومية في شارعنا منذ ثلاثة أيام") == "ar"


def test_detect_language_darja():
    assert detect_language("ya jemaa m famech leau le dhaw f kalaa sghira soussa aaychekom") == "darja"
    assert detect_language("raw ma famech dhwaw f Avenue de la République men 4 ayem 9bal ma ysir mochkel") == "darja"
    assert detect_language("m fehmtech yakhi elwaktech 7al parking f bled arbii soussa keka kodem beb el gharbii") == "darja"


def test_extract_location_street_and_zip():
    loc = extract_location_rules("Major water leak on Oakwood Avenue near 11201.")
    assert loc is not None
    assert "Oakwood Avenue" in loc
    assert "11201" in loc


def test_extract_location_none_when_missing():
    assert extract_location_rules("The streetlights are completely dark at night.") is None


def test_extract_location_tunisian_derja():
    loc = extract_location_rules(
        "ya jemaa m famech leau le dhaw f kalaa sghira soussa aaychekom al9awou solution for 2 weeks"
    )
    assert loc is not None
    assert "kalaa sghira soussa" in loc.lower()


def test_priority_critical_keyword():
    level, reason = score_priority_rules("There is a gas leak in the basement!", similar_count=0)
    assert level == "Critical"
    assert "gas leak" in reason.lower()


def test_priority_high_from_risk_and_duration():
    level, _ = score_priority_rules(
        "No public lighting for three days, becoming dangerous at night.",
        similar_count=2,
    )
    assert level == "High"


def test_priority_high_from_hotspot():
    level, reason = score_priority_rules("Street lamp issue", similar_count=12)
    assert level == "High"
    assert "hotspot" in reason.lower()


def test_priority_medium():
    level, _ = score_priority_rules("Overflowing trash bin on corner.", similar_count=1)
    assert level == "Medium"


def test_priority_low():
    level, _ = score_priority_rules("Request to paint park bench.", similar_count=0)
    assert level == "Low"


def test_location_required_flag():
    assert check_location_status("Public lighting", None) == (True, True)
    assert check_location_status("Public lighting", "Oakwood Avenue") == (True, False)
    assert check_location_status("Noise", None) == (False, False)
