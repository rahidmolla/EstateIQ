"""Page smoke tests using Streamlit's AppTest (skipped if streamlit is not installed)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PAGES = ["Home.py"] + [f"pages/{p.name}" for p in sorted((ROOT / "pages").glob("*.py"))]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_without_exception(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=90).run()
    assert not at.exception, [e.value for e in at.exception]


def test_price_prediction_button_flow():
    at = AppTest.from_file(str(ROOT / "pages/1_Price_Prediction.py"), default_timeout=90).run()
    at.button[0].click().run()          # the form's submit button
    assert not at.exception
    assert any("Estimated price" in m.value for m in at.markdown)
