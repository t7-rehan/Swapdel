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
    from ui.styles import COMPACT_SWAPDEL_CSS, SWAPDEL_CSS

    for label, css_text in (("raw", SWAPDEL_CSS), ("compact", COMPACT_SWAPDEL_CSS)):
        css_lower = css_text.lower()
        assert "transition: all" not in css_lower, label
        assert "transition:all" not in css_lower, label
        assert "@keyframes" not in css_lower, label
        assert "infinite" not in css_lower, label
        assert "prefers-reduced-motion: reduce" in css_lower, label
        assert "cubic-bezier(0.2,0.8,0.2,1)" in css_lower.replace(", ", ","), label
        assert "transition: blur" not in css_lower and "filter var(" not in css_lower, label
    assert len(COMPACT_SWAPDEL_CSS) < len(SWAPDEL_CSS)


def test_overview_composer_fragment_interaction(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception, at.exception
    at.button(key="ov_sample_0").click().run()
    assert not at.exception, at.exception
    assert "payment was deducted twice" in at.session_state["overview_message"].lower()


def test_consistent_subpages_functional_flow(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from core.model_router import ModelRouter
    from core.ticket_analyzer import TicketAnalyzer
    from database.sqlite_store import SQLiteStore
    from services.ticket_service import TicketService
    from tests.test_model_router import _FakeManager
    from ui.components import get_ticket_service

    store = SQLiteStore(db_path=tmp_path / "consistent_ui.db")
    service = TicketService(store=store)
    service._analyzer = TicketAnalyzer(router=ModelRouter(manager=_FakeManager()))
    service.create_ticket("My payment was deducted twice for invoice 1001.")
    monkeypatch.setattr(
        service,
        "discover_hub_models",
        lambda **kwargs: {"models": [], "total_fetched": 0, "from_cache": True, "error": None},
    )

    get_ticket_service.clear()
    for mod_path in (
        "ui.components.get_ticket_service",
        "ui.dashboard.get_ticket_service",
        "ui.new_ticket.get_ticket_service",
        "ui.bulk_upload.get_ticket_service",
        "ui.ticket_queue.get_ticket_service",
        "ui.knowledge_base_page.get_ticket_service",
        "ui.model_registry_page.get_ticket_service",
        "ui.model_monitor.get_ticket_service",
        "ui.model_lab.get_ticket_service",
        "ui.playground.get_ticket_service",
    ):
        monkeypatch.setattr(mod_path, lambda: service)

    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception, at.exception

    # Ticket Queue view callback & detail rendering
    at.button(key="nav_Ticket Queue").click().run()
    assert not at.exception, at.exception
    _assert_no_indented_html_blocks(at, "Ticket Queue")
    at.button(key="qview_All Tickets").click().run()
    assert not at.exception, at.exception

    # Knowledge Base renders KPI grid + search controls
    at.button(key="nav_Knowledge Base").click().run()
    assert not at.exception, at.exception
    _assert_no_indented_html_blocks(at, "Knowledge Base")
    assert any("ui-kpi-grid" in m.value for m in at.markdown)

    # Model Registry + Explorer subview toggle
    at.button(key="nav_Model Registry").click().run()
    assert not at.exception, at.exception
    _assert_no_indented_html_blocks(at, "Model Registry")
    at.button(key="reg_subview_explorer").click().run()
    assert not at.exception, at.exception
    _assert_no_indented_html_blocks(at, "Model Explorer")

    # Model Monitor renders routing telemetry & Altair latency chart
    at.button(key="nav_Model Monitor").click().run()
    assert not at.exception, at.exception
    _assert_no_indented_html_blocks(at, "Model Monitor")

    # Model Playground mode toggle keeps Execution Device mounted
    at.button(key="nav_Model Playground").click().run()
    assert not at.exception, at.exception
    _assert_no_indented_html_blocks(at, "Model Playground")
    at.radio(key="pg_mode").set_value("Side-by-Side Comparison").run()
    assert not at.exception, at.exception
    assert at.selectbox(key="pg_device_pref") is not None

    get_ticket_service.clear()


def test_qa_forms_validation_pagination_and_responsive_css(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from core.model_router import ModelRouter
    from core.ticket_analyzer import TicketAnalyzer
    from database.sqlite_store import SQLiteStore
    from services.ticket_service import TicketService
    from tests.test_model_router import _FakeManager
    from ui.components import get_ticket_service
    from ui.styles import COMPACT_SWAPDEL_CSS, SWAPDEL_CSS

    # 1. Verify responsive breakpoints, contrast token, overflow safety, no decorative gradients
    raw_lower = SWAPDEL_CSS.lower()
    compact_lower = COMPACT_SWAPDEL_CSS.lower()
    for css_text in (raw_lower, compact_lower):
        assert "linear-gradient" not in css_text
        assert "overflow-wrap:anywhere" in css_text.replace(": ", ":")
        for bp in ("max-width:960px", "max-width:900px", "max-width:768px", "max-width:520px"):
            assert bp in css_text.replace(": ", ":")
    assert "#5b6779" in raw_lower

    # 2. Seed 26 tickets so Ticket Queue & Model Monitor test real pagination (>25 rows)
    store = SQLiteStore(db_path=tmp_path / "qa_flow.db")
    service = TicketService(store=store)
    service._analyzer = TicketAnalyzer(router=ModelRouter(manager=_FakeManager()))
    for idx in range(26):
        service.create_ticket(
            f"Ticket {idx}: customer payment deducted twice for order #{1000 + idx}."
        )
    monkeypatch.setattr(
        service,
        "discover_hub_models",
        lambda **kwargs: {"models": [], "total_fetched": 0, "from_cache": True, "error": None},
    )
    get_ticket_service.clear()
    for mod_path in (
        "ui.components.get_ticket_service",
        "ui.dashboard.get_ticket_service",
        "ui.new_ticket.get_ticket_service",
        "ui.bulk_upload.get_ticket_service",
        "ui.ticket_queue.get_ticket_service",
        "ui.knowledge_base_page.get_ticket_service",
        "ui.model_registry_page.get_ticket_service",
        "ui.model_monitor.get_ticket_service",
        "ui.model_lab.get_ticket_service",
        "ui.playground.get_ticket_service",
    ):
        monkeypatch.setattr(mod_path, lambda: service)

    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception, at.exception

    # Overview validation error on too-short message
    at.text_area(key="overview_message").set_value("hi").run()
    analyze_btn = next(b for b in at.button if "Analyze Ticket" in b.label)
    analyze_btn.click().run()
    assert not at.exception, at.exception
    assert len(at.warning) >= 1

    # Overview valid submission
    at.text_area(key="overview_message").set_value("My card was charged twice today.").run()
    analyze_btn = next(b for b in at.button if "Analyze Ticket" in b.label)
    analyze_btn.click().run()
    assert not at.exception, at.exception
    assert st_has_ticket_id(at, 27)

    # New Ticket validation + valid submit
    at.button(key="nav_New Ticket").click().run()
    assert not at.exception, at.exception
    at.text_area(key="new_ticket_input").set_value("ab").run()
    next(b for b in at.button if "Submit & Analyze" in b.label).click().run()
    assert len(at.warning) >= 1

    at.text_area(key="new_ticket_input").set_value("App crashes whenever logging in.").run()
    next(b for b in at.button if "Submit & Analyze" in b.label).click().run()
    assert not at.exception, at.exception
    assert any("Ticket #28" in s.value for s in at.success)

    # Ticket Queue pagination (>25 items -> 2 pages) and Queue Records header order
    at.button(key="nav_Ticket Queue").click().run()
    assert not at.exception, at.exception
    captions = [c.value for c in at.caption]
    assert any("View: **All Tickets**" in c for c in captions)
    assert any("Queue Records" in m.value for m in at.markdown)
    at.button(key="queue_next_page").click().run()
    assert not at.exception, at.exception
    assert at.session_state["queue_page_num"] == 2
    at.button(key="queue_prev_page").click().run()
    assert not at.exception, at.exception
    assert at.session_state["queue_page_num"] == 1

    # Ticket Queue review override submission
    at.button(key="save_review_28").click().run()
    assert not at.exception, at.exception
    assert any("Ticket #28" in s.value for s in at.success)

    # Model Monitor pagination (>25 inference/routing events)
    at.button(key="nav_Model Monitor").click().run()
    assert not at.exception, at.exception
    at.button(key="mon_route_next").click().run()
    assert not at.exception, at.exception
    assert at.session_state["mon_route_page"] == 2

    get_ticket_service.clear()


def st_has_ticket_id(at: AppTest, ticket_id: int) -> bool:
    return any(f"Ticket #{ticket_id}" in m.value for m in at.markdown)
