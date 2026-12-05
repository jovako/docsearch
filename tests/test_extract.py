"""Text repair for PDF extraction; cases taken from the indexed lecture scripts."""
import unicodedata

import pytest

from src.extract import clean_text, extract


@pytest.mark.parametrize(
    "raw, clean",
    [
        ("L¨osung", "Lösung"),
        ("f¨ur die ¨Ubung", "für die Übung"),
        ("Gr¨oße", "Größe"),
        ("¨Anderung", "Änderung"),
        ("reﬂects", "reflects"),
        ("Deﬁnition", "Definition"),
        ("ﬂ¨ache", "fläche"),
        ("Caf´e", "Café"),
        ("˚Angstr¨om", "Ångström"),
    ],
)
def test_accents_and_ligatures_are_repaired(raw, clean):
    assert clean_text(raw) == clean


def test_second_derivative_keeps_its_dots():
    # "m ¨x + kx = 0": the dots belong to x (ẍ), there is no umlaut x.
    assert clean_text("m ¨x + kx = 0") == "m ẍ + kx = 0"  # ẍ, a single character
    assert clean_text("¨q") == unicodedata.normalize("NFC", "q̈")  # no single character: q + dots


@pytest.mark.parametrize("text", ["x² + y²", "E = mc²", "½ ħω", "Lösung", "plain text", "a ¨ b", "¨1"])
def test_other_text_is_left_alone(text):
    assert clean_text(text) == unicodedata.normalize("NFC", text)


def test_extract_applies_the_repair(tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text("Die L¨osung der Gleichung")
    assert extract(f) == [(None, "Die Lösung der Gleichung")]
