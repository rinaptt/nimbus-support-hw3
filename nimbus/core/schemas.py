from pydantic import BaseModel, Field

from nimbus.core.enums import ProposalStatus, ServiceId, TicketPriority, TicketStatus


class Identity(BaseModel):
    user_id: str
    tenant_id: str


class CreateTicketRequest(BaseModel):
    service_id: ServiceId
    subject: str = Field(min_length=1, max_length=256)
    description: str = Field(min_length=1)
    priority: TicketPriority = TicketPriority.P3


class TicketResponse(BaseModel):
    ticket_id: str
    user_id: str
    tenant_id: str
    service_id: ServiceId
    subject: str
    description: str
    priority: TicketPriority
    status: TicketStatus


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=8000)


class MemoryUpsertRequest(BaseModel):
    memory_key: str = Field(min_length=1, max_length=128)
    value: str = Field(min_length=1, max_length=2000)


class ConfirmProposalRequest(BaseModel):
    idempotency_key: str = Field(min_length=1, max_length=128)


class SearchKnowledgeArgs(BaseModel):
    model_config = {"extra": "forbid"}
    query: str = Field(min_length=1, max_length=1000)


class ServiceStatusArgs(BaseModel):
    model_config = {"extra": "forbid"}
    service_id: ServiceId


class GetTicketArgs(BaseModel):
    model_config = {"extra": "forbid"}
    ticket_id: str = Field(min_length=1, max_length=64)


class ProposeTicketArgs(BaseModel):
    model_config = {"extra": "forbid"}
    service_id: ServiceId
    subject: str = Field(min_length=1, max_length=256)
    description: str = Field(min_length=1)
    priority: TicketPriority = TicketPriority.P3


class DocumentChunkOut(BaseModel):
    document_id: str
    version: int
    chunk_id: str
    title: str
    text: str
    score: float


class SearchKnowledgeResult(BaseModel):
    documents: list[DocumentChunkOut]
    index_version: str


class AccountResult(BaseModel):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int


class ServiceStatusResult(BaseModel):
    service_id: ServiceId
    region: str
    status: str
    incident_id: str | None
    description: str


class ProposeTicketResult(BaseModel):
    proposal_id: str
    status: ProposalStatus
    service_id: ServiceId
    subject: str
    priority: TicketPriority
    message: str
