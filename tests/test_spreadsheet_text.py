# Adapted from FYPA (github.com/anarthrous-eda/FYPA) tests/test_spreadsheet_text.py on its
# fix/security-audit branch (from commit a0b699c). AGPL-3.0-or-later; see NOTICE.
"""Names from a design in CSV files and copied tables."""
import pytest

from fyta.importers.tables import clean_cell
from fyta.spreadsheet import excel_text


@pytest.mark.parametrize("text", [
    '=HYPERLINK("http://a","b")', "+3V3", "-5V", "@SUM(A1)", '"=1+1"', "x;=1+1;y",
    "x; @a", "0603", "1-4"])
def test_text_a_spreadsheet_would_run_or_change_is_quoted(text):
    out = excel_text(text)
    assert out.startswith('="') and out.endswith('"')
    assert out[2:-1].replace('""', '"') == text


@pytest.mark.parametrize("text", ["GND", "U1; U2", "-1.5", "1e-3", "", "-", "a=b"])
def test_ordinary_text_is_left_alone(text):
    assert excel_text(text) == text


def test_long_text_is_not_put_in_a_formula():
    assert excel_text("=" + "a" * 300).startswith("'=")


@pytest.mark.parametrize("text", ["+3V3", "0603", 'a"b;=1', "@x"])
def test_the_import_takes_the_quoting_off(text):
    assert clean_cell(excel_text(text)) == text
