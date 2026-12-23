"""Pydantic v2 request and response schemas with OpenAPI examples for Swapdel REST API."""

from typing import Any, Dict, List, Literal, Optional
import json

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from config.settings import (
    ALL_CATEGORIES,
    API_MAX_METADATA_BYTES,
    API_MAX_METADATA_KEYS,
    DEPARTMENT_MAP,
    MAX_MESSAGE_LENGTH,
    MIN_MESSAGE_LENGTH,
    SIMILARITY_THRESHOLD,
)


class TicketCreateRequest(BaseModel):
    """Incoming payload to analyze and persist a customer support message."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "message": "My payment was deducted twice for the same order.",
                "external_ticket_id": "ZD-90412",
                "metadata": {"channel": "web_chat", "region": "us-east"},
                "translate_to_english": False,
                "similarity_threshold": 0.5,
            }
        },
    )

    message: str = Field(
        ...,
        validation_alias=AliasChoices("message", "customer_message"),
        min_length=MIN_MESSAGE_LENGTH,
        max_length=MAX_MESSAGE_LENGTH,
        description="Customer support message in English, Hindi, or Marathi.",
    )
    external_ticket_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional ticket ID from the caller's upstream helpdesk/CRM.",
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional caller metadata dictionary (max 20 keys / 4 KB JSON).",
    )
    translate_to_english: bool = Field(
        default=False,
        description="Generate an optional English translation when message is Hindi/Marathi.",
    )
    similarity_threshold: float = Field(
        default=SIMILARITY_THRESHOLD,
        ge=0.0,
        le=1.0,
        description="Cosine similarity threshold for duplicate detection.",
    )
    language_override: Optional[Literal["auto", "en", "hi", "mr"]] = Field(
        default=None,
        description="Optional manual language override when auto-detection encounters ambiguous or mixed text.",
    )
    routing_strategy: Optional[Literal["Balanced", "Accuracy First", "Speed First", "Resource Efficient"]] = Field(
        default="Balanced",
        description="Dynamic model routing strategy selecting models by quality, speed, resource usage, and health.",
    )

    @field_validator("message")
    @classmethod
    def _strip_message(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < MIN_MESSAGE_LENGTH:
            raise ValueError(f"Message must contain at least {MIN_MESSAGE_LENGTH} non-whitespace characters.")
        return cleaned

    @field_validator("metadata")
    @classmethod
    def _check_metadata(cls, v: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if v is None:
            return None
        if len(v) > API_MAX_METADATA_KEYS:
            raise ValueError(f"metadata cannot contain more than {API_MAX_METADATA_KEYS} keys.")
        if len(json.dumps(v, default=str).encode("utf-8")) > API_MAX_METADATA_BYTES:
            raise ValueError(f"metadata JSON size cannot exceed {API_MAX_METADATA_BYTES} bytes.")
        return v


class TicketUpdateRequest(BaseModel):
    """Partial update payload for modifying ticket status, routing, or human review."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "ticket_status": "In Progress",
                "assigned_department": "Finance",
                "suggested_priority": "High",
                "reviewer_notes": "Verified duplicate authorization hold with gateway logs.",
            }
        }
    )

    ticket_status: Optional[Literal["New", "In Progress", "Resolved"]] = None
    assigned_department: Optional[str] = None
    suggested_priority: Optional[Literal["Critical", "High", "Medium", "Low"]] = None
    final_category: Optional[str] = None
    human_review_status: Optional[Literal["NEEDS_REVIEW", "AUTO_APPROVED", "REVIEWED"]] = None
    escalation_status: Optional[Literal["None", "Recommended", "Escalated"]] = None
    reviewer_notes: Optional[str] = Field(default=None, max_length=1000)
    approve_ai: bool = False

    @field_validator("assigned_department")
    @classmethod
    def _valid_department(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in set(DEPARTMENT_MAP.values()):
            raise ValueError(f"Unsupported department '{v}'.")
        return v

    @field_validator("final_category")
    @classmethod
    def _valid_category(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in ALL_CATEGORIES:
            raise ValueError(f"Unsupported category '{v}'.")
        return v


class WebhookDeliverySummary(BaseModel):
    event_type: str
    target_url: str
    attempt_count: int
    status: str
    http_status: Optional[int] = None
    error_message: str = ""


class TicketCreateResponse(BaseModel):
    """Structured AI analysis and routing result returned after ticket creation."""

    ticket_id: int
    external_ticket_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    predicted_category: str
    category_model_score: float
    sentiment: str
    sentiment_model_score: float
    department: str
    suggested_priority: str
    priority_reason: str
    human_review_required: bool
    human_review_status: str
    review_reason: str
    detected_language: str
    language_name: str
    models: Dict[str, str]
    model_revisions: Dict[str, Dict[str, str]] = Field(default_factory=dict)
    config_hash: str = ""
    inference_config: Dict[str, Any] = Field(default_factory=dict)
    inference_latency_ms: float
    model_loading_time_ms: float
    sla: Dict[str, Any] = Field(default_factory=dict)
    explainability: Dict[str, Any] = Field(default_factory=dict)
    routing_strategy: str = "Balanced"
    routing_decisions: Dict[str, Any] = Field(default_factory=dict)
    webhook_deliveries: List[WebhookDeliverySummary] = Field(default_factory=list)


class TicketRecordResponse(BaseModel):
    """Persisted ticket state with original immutable AI outputs and current routing."""

    ticket_id: int
    external_ticket_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    original_message: str
    predicted_category: str
    final_category: str
    category_model_score: float
    sentiment: str
    sentiment_model_score: float
    assigned_department: str
    suggested_priority: str
    priority_reason: str
    human_review_required: bool
    human_review_status: str
    review_reason: str
    review_outcome: str
    ticket_status: str
    escalation_status: str
    detected_language: str
    language_name: str
    models: Dict[str, str]
    model_revisions: Dict[str, Dict[str, str]] = Field(default_factory=dict)
    config_hash: str = ""
    inference_config: Dict[str, Any] = Field(default_factory=dict)
    model_loading_time_ms: float
    inference_latency_ms: float
    sla: Dict[str, Any] = Field(default_factory=dict)
    explainability: Dict[str, Any] = Field(default_factory=dict)
    routing_strategy: str = "Balanced"
    routing_decisions: Dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: Optional[str] = None


class TicketAuditEventResponse(BaseModel):
    """Single immutable audit trail entry for a ticket."""

    id: int
    ticket_id: int
    event_type: str
    actor: str
    summary: str
    previous_state: Dict[str, Any] = Field(default_factory=dict)
    new_state: Dict[str, Any] = Field(default_factory=dict)
    details: Dict[str, Any] = Field(default_factory=dict)
    created_at: str


class TicketAuditTrailResponse(BaseModel):
    """Chronological append-only audit trail for a support ticket."""

    ticket_id: int
    events: List[TicketAuditEventResponse]


class TicketListResponse(BaseModel):
    total: int
    tickets: List[TicketRecordResponse]


class ModelRegistryItem(BaseModel):
    key: str
    display_name: str
    model_id: str
    task: str
    description: str
    hf_url: str
    requested_revision: str = "main"
    resolved_revision: str = ""
    version_label: str = ""
    status: str
    device: str
    load_time_ms: Optional[float] = None


class ModelRegistryResponse(BaseModel):
    models: List[ModelRegistryItem]


class HealthResponse(BaseModel):
    status: str
    database: str
    loaded_models: int
    total_registered_models: int
    tickets_count: int
    cuda_available: bool
