"""FastAPI application exposing Swapdel ticket analysis, queue, models, health, and webhooks."""

import json
import os
from typing import Optional

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, status

from api.schemas import (
    HealthResponse,
    ModelRegistryResponse,
    TicketAuditEventResponse,
    TicketAuditTrailResponse,
    TicketCreateRequest,
    TicketCreateResponse,
    TicketListResponse,
    TicketRecordResponse,
    TicketUpdateRequest,
    WebhookDeliverySummary,
)
from api.security import (
    RequestSizeLimitMiddleware,
    SlidingWindowRateLimiter,
    build_auth_and_rate_limit_dependency,
    register_exception_handlers,
)
from config.settings import (
    API_MAX_REQUEST_BYTES,
    API_RATE_LIMIT_REQUESTS,
    API_RATE_LIMIT_WINDOW_SECONDS,
)
from core.webhooks import WebhookDispatcher
from services.ticket_service import TicketService

_OPENAPI_DESCRIPTION = """
REST API for **Swapdel** (*Every customer message. Routed intelligently.*).

### Authentication
All `/api/*` endpoints require a valid API key via `X-API-Key` header or `Authorization: Bearer <key>`,
configured via `SWAPDEL_API_KEY` or `SWAPDEL_API_KEYS` environment variables.

### Example Request (`POST /api/tickets`)
```bash
curl -X POST http://127.0.0.1:8000/api/tickets \\
  -H "Content-Type: application/json" \\
  -H "X-API-Key: $SWAPDEL_API_KEY" \\
  -d '{"message":"My payment was deducted twice for the same order.","external_ticket_id":"ZD-90412","metadata":{"channel":"api"}}'
```
"""


def _serialize_ticket_row(row: dict, service: TicketService) -> TicketRecordResponse:
    sla_info = service.get_ticket_sla(row)
    return TicketRecordResponse(
        ticket_id=int(row["id"]),
        external_ticket_id=row.get("external_ticket_ref") or None,
        metadata=json.loads(row.get("metadata_json") or "{}"),
        original_message=row["original_message"],
        predicted_category=row["predicted_category"],
        final_category=row.get("final_category") or row["predicted_category"],
        category_model_score=float(row["category_model_score"]),
        sentiment=row["sentiment"],
        sentiment_model_score=float(row["sentiment_model_score"]),
        assigned_department=row["assigned_department"],
        suggested_priority=row["suggested_priority"],
        priority_reason=row["priority_reason"],
        human_review_required=bool(
            row["human_review_status"] == "NEEDS_REVIEW"
            or row.get("priority_review_required")
        ),
        human_review_status=row["human_review_status"],
        review_reason=row.get("review_reason") or "",
        review_outcome=row.get("review_outcome") or "PENDING",
        ticket_status=row["ticket_status"],
        escalation_status=sla_info["escalation_status"],
        detected_language=row.get("detected_language") or "en",
        language_name=row.get("language_name") or "English",
        models=json.loads(row.get("model_ids") or "{}"),
        model_revisions=json.loads(row.get("model_revisions_json") or "{}"),
        config_hash=row.get("config_hash") or "",
        inference_config=json.loads(row.get("inference_config_json") or "{}"),
        model_loading_time_ms=float(row["model_loading_time_ms"]),
        inference_latency_ms=float(row["inference_time_ms"]),
        sla=sla_info,
        explainability=service.get_ticket_explainability(int(row["id"])),
        routing_strategy=row.get("routing_strategy") or "Balanced",
        routing_decisions=json.loads(row.get("routing_decisions_json") or "{}"),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]) if row.get("updated_at") else None,
    )


def create_api_app(
    service: Optional[TicketService] = None,
    api_keys: Optional[list[str]] = None,
    max_request_bytes: int = API_MAX_REQUEST_BYTES,
    rate_limit_requests: Optional[int] = None,
    rate_limit_window_seconds: Optional[int] = None,
) -> FastAPI:
    """Create configured FastAPI app sharing Swapdel's TicketService, ModelManager, and SQLiteStore."""
    active_service = service or TicketService()

    limit_req = (
        rate_limit_requests
        if rate_limit_requests is not None
        else int(os.getenv("SWAPDEL_RATE_LIMIT_REQUESTS", str(API_RATE_LIMIT_REQUESTS)))
    )
    limit_win = (
        rate_limit_window_seconds
        if rate_limit_window_seconds is not None
        else int(os.getenv("SWAPDEL_RATE_LIMIT_WINDOW_SECONDS", str(API_RATE_LIMIT_WINDOW_SECONDS)))
    )
    limiter = SlidingWindowRateLimiter(max_requests=limit_req, window_seconds=limit_win)
    auth_dep = build_auth_and_rate_limit_dependency(
        explicit_keys=api_keys, rate_limiter=limiter
    )

    api = FastAPI(
        title="Swapdel Ticket Routing API",
        version="1.0.0",
        description=_OPENAPI_DESCRIPTION,
        docs_url="/docs",
        redoc_url="/redoc",
    )
    api.add_middleware(RequestSizeLimitMiddleware, max_bytes=max_request_bytes)
    register_exception_handlers(api)

    router = APIRouter(prefix="/api", dependencies=[Depends(auth_dep)])

    @router.post(
        "/tickets",
        response_model=TicketCreateResponse,
        status_code=status.HTTP_201_CREATED,
        summary="Analyze & Create Support Ticket",
    )
    def create_ticket(payload: TicketCreateRequest) -> TicketCreateResponse:
        res = active_service.create_ticket(
            message=payload.message,
            similarity_threshold=payload.similarity_threshold,
            translate_to_english=payload.translate_to_english,
            external_ticket_id=payload.external_ticket_id,
            metadata=payload.metadata,
            language_override=payload.language_override,
            routing_strategy=payload.routing_strategy or "Balanced",
            actor="system:rest_api",
        )
        analysis = res["analysis"]
        models = {
            "classification": analysis.classifier_model_id,
            "sentiment": analysis.sentiment_model_id,
        }
        if analysis.translation_model_id:
            models["translation"] = analysis.translation_model_id

        deliveries = [
            WebhookDeliverySummary(**item) for item in res.get("webhook_deliveries", [])
        ]
        return TicketCreateResponse(
            ticket_id=int(res["ticket_id"]),
            external_ticket_id=(payload.external_ticket_id or "").strip() or None,
            metadata=payload.metadata or {},
            predicted_category=analysis.predicted_category,
            category_model_score=round(float(analysis.category_model_score), 4),
            sentiment=analysis.predicted_sentiment,
            sentiment_model_score=round(float(analysis.sentiment_model_score), 4),
            department=analysis.assigned_department,
            suggested_priority=analysis.suggested_priority,
            priority_reason=analysis.priority_reason,
            human_review_required=bool(
                analysis.human_review_status == "NEEDS_REVIEW"
                or analysis.priority_review_required
            ),
            human_review_status=analysis.human_review_status,
            review_reason=analysis.review_reason,
            detected_language=analysis.detected_language,
            language_name=analysis.language_name,
            models=models,
            model_revisions=analysis.model_revisions,
            config_hash=analysis.config_hash,
            inference_config=analysis.inference_config,
            inference_latency_ms=round(float(analysis.inference_time_ms), 2),
            model_loading_time_ms=round(float(analysis.model_loading_time_ms), 2),
            sla=res.get("sla", {}),
            explainability=analysis.explainability,
            routing_strategy=analysis.routing_strategy,
            routing_decisions=analysis.routing_decisions,
            webhook_deliveries=deliveries,
        )

    @router.get(
        "/tickets",
        response_model=TicketListResponse,
        summary="List & Filter Support Tickets",
    )
    def list_tickets(
        search: Optional[str] = Query(default=None),
        category: Optional[str] = Query(default=None),
        department: Optional[str] = Query(default=None),
        priority: Optional[str] = Query(default=None),
        ticket_status: Optional[str] = Query(default=None, alias="status"),
        human_review_status: Optional[str] = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> TicketListResponse:
        rows, total = active_service.filter_tickets_paginated(
            search_query=search,
            category=category,
            department=department,
            priority=priority,
            ticket_status=ticket_status,
            human_review_status=human_review_status,
            limit=limit,
            offset=offset,
        )
        return TicketListResponse(
            total=total,
            tickets=[_serialize_ticket_row(r, active_service) for r in rows],
        )

    @router.get(
        "/tickets/{ticket_id}",
        response_model=TicketRecordResponse,
        summary="Retrieve Single Ticket",
    )
    def get_ticket(ticket_id: int) -> TicketRecordResponse:
        row = active_service.get_ticket(ticket_id)
        if not row:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Ticket #{ticket_id} not found.",
            )
        return _serialize_ticket_row(row, active_service)

    @router.patch(
        "/tickets/{ticket_id}",
        response_model=TicketRecordResponse,
        summary="Update Ticket Status, Routing, or Human Review",
    )
    def update_ticket(ticket_id: int, payload: TicketUpdateRequest) -> TicketRecordResponse:
        updated = active_service.patch_ticket(
            ticket_id=ticket_id,
            ticket_status=payload.ticket_status,
            assigned_department=payload.assigned_department,
            suggested_priority=payload.suggested_priority,
            final_category=payload.final_category,
            human_review_status=payload.human_review_status,
            escalation_status=payload.escalation_status,
            reviewer_notes=payload.reviewer_notes,
            approve_ai=payload.approve_ai,
        )
        if not updated:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Ticket #{ticket_id} not found.",
            )
        return _serialize_ticket_row(updated, active_service)

    @router.get(
        "/tickets/{ticket_id}/audit",
        response_model=TicketAuditTrailResponse,
        summary="Retrieve Chronological Ticket Audit Trail",
    )
    def get_ticket_audit_trail(ticket_id: int) -> TicketAuditTrailResponse:
        row = active_service.get_ticket(ticket_id)
        if not row:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Ticket #{ticket_id} not found.",
            )
        events = [
            TicketAuditEventResponse(
                id=int(ev["id"]),
                ticket_id=int(ev["ticket_id"]),
                event_type=ev["event_type"],
                actor=ev["actor"],
                summary=ev["summary"],
                previous_state=ev.get("previous_state", {}),
                new_state=ev.get("new_state", {}),
                details=ev.get("details", {}),
                created_at=str(ev["created_at"]),
            )
            for ev in active_service.get_ticket_audit_trail(ticket_id)
        ]
        return TicketAuditTrailResponse(ticket_id=ticket_id, events=events)

    @router.get(
        "/models",
        response_model=ModelRegistryResponse,
        summary="Inspect Registered AI Models & Cache State",
    )
    def list_models(include_experimental: bool = Query(default=False)) -> ModelRegistryResponse:
        models = active_service.get_registered_models(
            include_experimental=include_experimental
        )
        return ModelRegistryResponse(models=models)

    @router.get(
        "/health",
        response_model=HealthResponse,
        summary="Database & Model Router Health Status",
    )
    def health_check() -> HealthResponse:
        return HealthResponse(**active_service.get_health_status())

    api.include_router(router)
    api.state.ticket_service = active_service
    return api


app = create_api_app()
