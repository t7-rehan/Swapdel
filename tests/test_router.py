"""Unit tests for the model router using mocked inference."""

import pytest

from src.models.router import route_ticket, validate_message


class _FakeRegistry:
    def get_pipeline(self, key: str):
        if key == "classifier":
            return lambda text, candidate_labels: {
                "labels": ["Billing/Payment", "General Inquiry"],
                "scores": [0.82, 0.18],
            }
        if key == "sentiment":
            return lambda text: [{"label": "NEGATIVE", "score": 0.91}]
        raise KeyError(key)


def test_validate_message_rejects_empty_and_short():
    with pytest.raises(ValueError):
        validate_message("   ")
    with pytest.raises(ValueError):
        validate_message("hi")


def test_route_ticket_end_to_end_mocked(tmp_path):
    db_file = tmp_path / "router_test.db"
    result = route_ticket(
        "I was charged twice on my monthly invoice.",
        registry=_FakeRegistry(),
        db_path=db_file,
    )
    assert result.ticket_id == 1
    assert result.category == "Billing/Payment"
    assert result.department == "Finance"
    assert result.priority == "Urgent"
    assert result.sentiment == "NEGATIVE"
    assert result.needs_human_review is False
