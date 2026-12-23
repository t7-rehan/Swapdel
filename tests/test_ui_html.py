"""Regression tests ensuring UI HTML blocks never render as Markdown code blocks."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _assert_no_indented_html_blocks(at: AppTest, page: str) -> None:
    for elem in at.markdown:
        val = elem.value
        if "<div" in val or "<p" in val or "<span" in val:
            assert "\n" not in val or not any(
                line.startswith("    ") for line in val.splitlines()
            ), f"Indented HTML detected on {page}: {val[:120]}"


def test_all_pages_render_clean_html_without_code_blocks(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception, at.exception
    _assert_no_indented_html_blocks(at, "Overview")

    for page in [
        "New Ticket",
        "Bulk Upload",
        "Ticket Queue",
        "Knowledge Base",
        "Model Registry",
        "Model Monitor",
        "Model Lab",
        "Model Playground",
        "Overview",
    ]:
        at.button(key=f"nav_{page}").click().run()
        assert not at.exception, f"Exception on {page}: {at.exception}"
        _assert_no_indented_html_blocks(at, page)
