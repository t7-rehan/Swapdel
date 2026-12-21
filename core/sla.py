"""SLA target resolution, deadline calculation, and department SLA analytics."""

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from config.settings import (
    ESCALATION_STATUSES,
    PRIORITY_ORDER,
    SLA_APPROACHING_RATIO,
    SLA_TARGET_HOURS,
)


def parse_utc_timestamp(value: Any) -> Optional[datetime]:
    """Parse SQLite CURRENT_TIMESTAMP or ISO-8601 strings as timezone-aware UTC datetime."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    raw = str(value).strip()
    if not raw:
        return None
    normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        dt = datetime.fromisoformat(normalized)
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def format_utc_timestamp(dt: datetime) -> str:
    """Format a datetime in SQLite-compatible UTC string format."""
    utc_dt = dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return utc_dt.strftime("%Y-%m-%d %H:%M:%S")


def format_duration(seconds: float) -> str:
    """Format a duration in seconds into a concise human-readable string."""
    total_mins = max(1, int(round(abs(seconds) / 60.0))) if abs(seconds) >= 30 else 0
    if total_mins == 0:
        return "<1m"
    days, rem_mins = divmod(total_mins, 1440)
    hours, mins = divmod(rem_mins, 60)
    parts: List[str] = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if mins or not parts:
        parts.append(f"{mins}m")
    return " ".join(parts)


def compute_sla_deadline(
    created_at: Any,
    priority: str,
    sla_targets: Optional[Dict[str, float]] = None,
) -> Tuple[str, float]:
    """Compute SLA response deadline UTC string and target hours from creation timestamp."""
    targets = sla_targets or SLA_TARGET_HOURS
    target_hours = float(targets.get(priority, SLA_TARGET_HOURS["Medium"]))
    created_dt = parse_utc_timestamp(created_at) or datetime.now(timezone.utc)
    deadline_dt = created_dt + timedelta(hours=target_hours)
    return format_utc_timestamp(deadline_dt), target_hours


def evaluate_ticket_sla(
    ticket: Dict[str, Any],
    sla_targets: Optional[Dict[str, float]] = None,
    approaching_ratio: float = SLA_APPROACHING_RATIO,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Compute real-time SLA status, time remaining, awaiting state, and escalation status."""
    targets = sla_targets or SLA_TARGET_HOURS
    priority = ticket.get("suggested_priority") or "Medium"
    target_hours = float(
        targets.get(priority, ticket.get("sla_target_hours") or SLA_TARGET_HOURS["Medium"])
    )

    ref_now = parse_utc_timestamp(now) or datetime.now(timezone.utc)
    created_dt = parse_utc_timestamp(ticket.get("created_at")) or ref_now

    # Always align active targets if custom sla_targets was supplied; fallback to stored deadline otherwise
    if sla_targets is not None:
        deadline_dt = created_dt + timedelta(hours=target_hours)
    else:
        stored_target = ticket.get("sla_target_hours")
        if stored_target:
            target_hours = float(stored_target)
        deadline_dt = (
            parse_utc_timestamp(ticket.get("sla_deadline_at"))
            or (created_dt + timedelta(hours=target_hours))
        )

    ticket_status = ticket.get("ticket_status") or "New"
    responded_dt = parse_utc_timestamp(ticket.get("responded_at"))
    is_resolved = ticket_status == "Resolved"
    has_responded = responded_dt is not None or is_resolved or ticket_status == "In Progress"

    stored_esc = ticket.get("escalation_status") or "None"
    if stored_esc not in ESCALATION_STATUSES:
        stored_esc = "None"

    if has_responded:
        completion_dt = (
            responded_dt
            or parse_utc_timestamp(ticket.get("reviewed_at"))
            or parse_utc_timestamp(ticket.get("updated_at"))
            or ref_now
        )
        delta_sec = (deadline_dt - completion_dt).total_seconds()
        sla_status = "Met" if delta_sec >= 0 else "Overdue"
        time_label = (
            f"Met ({format_duration(delta_sec)} early)"
            if delta_sec >= 0
            else f"Breached by {format_duration(delta_sec)}"
        )
        awaiting_response = False
        remaining_sec = delta_sec
        effective_esc = stored_esc
    else:
        awaiting_response = True
        remaining_sec = (deadline_dt - ref_now).total_seconds()
        approaching_sec = max(target_hours * 3600.0 * approaching_ratio, 60.0)
        if remaining_sec <= 0:
            sla_status = "Overdue"
            time_label = f"{format_duration(remaining_sec)} overdue"
        elif remaining_sec <= approaching_sec:
            sla_status = "Approaching"
            time_label = f"{format_duration(remaining_sec)} left"
        else:
            sla_status = "On Track"
            time_label = f"{format_duration(remaining_sec)} left"

        if stored_esc == "Escalated":
            effective_esc = "Escalated"
        elif sla_status == "Overdue" or priority == "Critical":
            effective_esc = "Recommended"
        else:
            effective_esc = stored_esc

    return {
        "created_at": format_utc_timestamp(created_dt),
        "target_hours": target_hours,
        "response_deadline": format_utc_timestamp(deadline_dt),
        "time_remaining_seconds": remaining_sec,
        "time_remaining_label": time_label,
        "sla_status": sla_status,
        "escalation_status": effective_esc,
        "awaiting_response": awaiting_response,
    }


def compute_sla_dashboard_metrics(
    tickets: List[Dict[str, Any]],
    sla_targets: Optional[Dict[str, float]] = None,
    approaching_ratio: float = SLA_APPROACHING_RATIO,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Compute SLA, urgency, awaiting-response, and department-wise SLA metrics from tickets."""
    total = len(tickets)
    if total == 0:
        return {
            "total_tickets": 0,
            "critical_count": 0,
            "critical_open_count": 0,
            "approaching_count": 0,
            "overdue_count": 0,
            "overdue_open_count": 0,
            "awaiting_response_count": 0,
            "escalated_count": 0,
            "department_performance": [],
            "at_risk_tickets": [],
        }

    critical_count = 0
    critical_open_count = 0
    approaching_count = 0
    overdue_count = 0
    overdue_open_count = 0
    awaiting_response_count = 0
    escalated_count = 0

    dept_buckets: Dict[str, Dict[str, Any]] = {}
    at_risk: List[Dict[str, Any]] = []

    for ticket in tickets:
        sla = evaluate_ticket_sla(
            ticket,
            sla_targets=sla_targets,
            approaching_ratio=approaching_ratio,
            now=now,
        )
        priority = ticket.get("suggested_priority") or "Medium"
        dept = ticket.get("assigned_department") or "General Support"
        is_open = (ticket.get("ticket_status") or "New") != "Resolved"

        if priority == "Critical":
            critical_count += 1
            if is_open:
                critical_open_count += 1
        if sla["sla_status"] == "Approaching":
            approaching_count += 1
        if sla["sla_status"] == "Overdue":
            overdue_count += 1
            if sla["awaiting_response"] or is_open:
                overdue_open_count += 1
        if sla["awaiting_response"]:
            awaiting_response_count += 1
        if sla["escalation_status"] in ("Escalated", "Recommended"):
            escalated_count += 1

        bucket = dept_buckets.setdefault(
            dept,
            {
                "department": dept,
                "total_tickets": 0,
                "awaiting_response": 0,
                "critical_high_count": 0,
                "approaching_count": 0,
                "overdue_count": 0,
                "met_count": 0,
                "escalated_count": 0,
            },
        )
        bucket["total_tickets"] += 1
        if sla["awaiting_response"]:
            bucket["awaiting_response"] += 1
        if priority in ("Critical", "High"):
            bucket["critical_high_count"] += 1
        if sla["sla_status"] == "Approaching":
            bucket["approaching_count"] += 1
        elif sla["sla_status"] == "Overdue":
            bucket["overdue_count"] += 1
        elif sla["sla_status"] == "Met":
            bucket["met_count"] += 1
        if sla["escalation_status"] in ("Escalated", "Recommended"):
            bucket["escalated_count"] += 1

        if (
            priority == "Critical"
            or sla["sla_status"] in ("Overdue", "Approaching")
            or sla["escalation_status"] == "Escalated"
        ) and is_open:
            at_risk.append(
                {
                    "id": int(ticket["id"]),
                    "priority": priority,
                    "department": dept,
                    "ticket_status": ticket.get("ticket_status") or "New",
                    "sla_status": sla["sla_status"],
                    "time_remaining_label": sla["time_remaining_label"],
                    "time_remaining_seconds": sla["time_remaining_seconds"],
                    "response_deadline": sla["response_deadline"],
                    "escalation_status": sla["escalation_status"],
                    "message": ticket.get("original_message", ""),
                }
            )

    dept_rows: List[Dict[str, Any]] = []
    for bucket in dept_buckets.values():
        non_overdue = bucket["total_tickets"] - bucket["overdue_count"]
        compliance_pct = (
            round(non_overdue / bucket["total_tickets"] * 100.0, 1)
            if bucket["total_tickets"] > 0
            else 100.0
        )
        dept_rows.append({**bucket, "sla_compliance_pct": compliance_pct})

    dept_rows.sort(
        key=lambda r: (r["overdue_count"], r["approaching_count"], r["critical_high_count"], r["total_tickets"]),
        reverse=True,
    )
    at_risk.sort(
        key=lambda item: (
            -PRIORITY_ORDER.get(item["priority"], 0),
            item["time_remaining_seconds"],
        )
    )

    return {
        "total_tickets": total,
        "critical_count": critical_count,
        "critical_open_count": critical_open_count,
        "approaching_count": approaching_count,
        "overdue_count": overdue_count,
        "overdue_open_count": overdue_open_count,
        "awaiting_response_count": awaiting_response_count,
        "escalated_count": escalated_count,
        "department_performance": dept_rows,
        "at_risk_tickets": at_risk,
    }
