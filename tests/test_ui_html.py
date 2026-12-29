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


def test_overview_renders_kpi_grid_and_charts_with_ticket_data(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from core.model_router import ModelRouter
    from core.ticket_analyzer import TicketAnalyzer
    from database.sqlite_store import SQLiteStore
    from services.ticket_service import TicketService
    from tests.test_model_router import _FakeManager
    from ui.components import get_ticket_service

    store = SQLiteStore(db_path=tmp_path / "ov_ui.db")
    mgr = _FakeManager()
    seed_service = TicketService(
        analyzer=TicketAnalyzer(router=ModelRouter(manager=mgr)),
        store=store,
        manager=mgr,
    )
    t1 = seed_service.create_ticket("I was charged twice on my monthly invoice.")["ticket_id"]
    t2 = seed_service.create_ticket("Billing statement looks confusing.")["ticket_id"]
    seed_service.submit_human_review(
        ticket_id=t1,
        reviewer_notes="Confirmed duplicate charge.",
        approve_ai=True,
    )
    seed_service.submit_human_review(
        ticket_id=t2,
        final_category="General Inquiry",
        final_department="General Support",
        final_priority="Low",
        ticket_status="In Progress",
        reviewer_notes="General layout question.",
        approve_ai=False,
    )
    service = TicketService(store=store)
    get_ticket_service.clear()
    monkeypatch.setattr("ui.components.get_ticket_service", lambda: service)
    monkeypatch.setattr("ui.dashboard.get_ticket_service", lambda: service)

    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception, at.exception
    _assert_no_indented_html_blocks(at, "Overview")
    rendered_html = "\n".join(m.value for m in at.markdown)
    assert "ov-kpi-grid" in rendered_html
    assert "ov-substrip" in rendered_html
    assert "Tickets &amp; SLA Status by Department" in rendered_html
    assert "AI Triage &amp; Human Review Outcomes" in rendered_html
    assert "Department-Wise SLA Performance" in rendered_html
    assert len(at.get("vega_lite_chart")) == 2
    get_ticket_service.clear()


def test_styles_enforce_controlled_interaction_rules():
    from ui.styles import SWAPDEL_CSS

    css_lower = SWAPDEL_CSS.lower()
    assert "transition: all" not in css_lower
    assert "@keyframes" not in css_lower
    assert "infinite" not in css_lower
    assert "prefers-reduced-motion: reduce" in css_lower
    assert "cubic-bezier(0.2, 0.8, 0.2, 1)" in css_lower
    assert "transition: blur" not in css_lower and "filter var(" not in css_lower
