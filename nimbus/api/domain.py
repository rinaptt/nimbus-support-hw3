import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from nimbus.core.enums import ServiceId, TicketPriority, TicketStatus
from nimbus.core.schemas import (
    AccountResult,
    CreateTicketRequest,
    Identity,
    ServiceStatusResult,
    TicketResponse,
)
from nimbus.core.security import get_current_identity, get_namespace
from nimbus.storage.db import get_db, init_db
from nimbus.storage.models import DomainAccount, DomainServiceStatus, DomainTicket


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield


app = FastAPI(title="NimbusDesk Domain API", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/account", response_model=AccountResult)
async def get_account(
    identity: Annotated[Identity, Depends(get_current_identity)],
    namespace: Annotated[str, Depends(get_namespace)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> AccountResult:
    res = await db.execute(
        select(DomainAccount).where(
            DomainAccount.namespace == namespace,
            DomainAccount.tenant_id == identity.tenant_id,
        )
    )
    acc = res.scalar_one_or_none()
    if not acc:
        raise HTTPException(status_code=404, detail="Account not found")
    return AccountResult(
        tenant_id=acc.tenant_id,
        name=acc.name,
        plan=acc.plan,
        region=acc.region,
        storage_used_gib=acc.storage_used_gib,
        storage_limit_gib=acc.storage_limit_gib,
    )


@app.get("/services/{service_id}/status", response_model=ServiceStatusResult)
async def get_service_status(
    service_id: ServiceId,
    identity: Annotated[Identity, Depends(get_current_identity)],
    namespace: Annotated[str, Depends(get_namespace)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> ServiceStatusResult:
    acc_res = await db.execute(
        select(DomainAccount).where(
            DomainAccount.namespace == namespace,
            DomainAccount.tenant_id == identity.tenant_id,
        )
    )
    acc = acc_res.scalar_one_or_none()
    if not acc:
        raise HTTPException(status_code=404, detail="Tenant account not found")

    st_res = await db.execute(
        select(DomainServiceStatus).where(
            DomainServiceStatus.namespace == namespace,
            DomainServiceStatus.service_id == service_id.value,
            DomainServiceStatus.region == acc.region,
        )
    )
    st = st_res.scalar_one_or_none()
    if not st:
        raise HTTPException(status_code=404, detail="Service status not found")
    return ServiceStatusResult(
        service_id=ServiceId(st.service_id),
        region=st.region,
        status=st.status,
        incident_id=st.incident_id,
        description=st.description,
    )


@app.get("/tickets/{ticket_id}", response_model=TicketResponse)
async def get_ticket(
    ticket_id: str,
    identity: Annotated[Identity, Depends(get_current_identity)],
    namespace: Annotated[str, Depends(get_namespace)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> TicketResponse:
    res = await db.execute(
        select(DomainTicket).where(
            DomainTicket.namespace == namespace,
            DomainTicket.ticket_id == ticket_id,
        )
    )
    ticket = res.scalar_one_or_none()
    if not ticket or ticket.tenant_id != identity.tenant_id:
        raise HTTPException(status_code=404, detail="Ticket not found")

    if ticket.user_id != identity.user_id:
        raise HTTPException(status_code=403, detail="Access denied")

    return TicketResponse(
        ticket_id=ticket.ticket_id,
        user_id=ticket.user_id,
        tenant_id=ticket.tenant_id,
        service_id=ServiceId(ticket.service_id),
        subject=ticket.subject,
        description=ticket.description,
        priority=TicketPriority(ticket.priority),
        status=TicketStatus(ticket.status),
    )


@app.post("/tickets", response_model=TicketResponse)
async def create_ticket(
    payload: CreateTicketRequest,
    identity: Annotated[Identity, Depends(get_current_identity)],
    namespace: Annotated[str, Depends(get_namespace)],
    db: Annotated[AsyncSession, Depends(get_db)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    x_fault_mode: Annotated[str | None, Header(alias="X-Fault-Mode")] = None,
) -> TicketResponse:
    if not idempotency_key:
        raise HTTPException(
            status_code=400, detail="Idempotency-Key header is required"
        )

    existing_res = await db.execute(
        select(DomainTicket).where(
            DomainTicket.namespace == namespace,
            DomainTicket.user_id == identity.user_id,
            DomainTicket.idempotency_key == idempotency_key,
        )
    )
    existing = existing_res.scalar_one_or_none()
    if existing:
        return TicketResponse(
            ticket_id=existing.ticket_id,
            user_id=existing.user_id,
            tenant_id=existing.tenant_id,
            service_id=ServiceId(existing.service_id),
            subject=existing.subject,
            description=existing.description,
            priority=TicketPriority(existing.priority),
            status=TicketStatus(existing.status),
        )

    new_ticket = DomainTicket(
        namespace=namespace,
        ticket_id=f"T-{uuid.uuid4().hex[:6].upper()}",
        user_id=identity.user_id,
        tenant_id=identity.tenant_id,
        service_id=payload.service_id.value,
        subject=payload.subject,
        description=payload.description,
        priority=payload.priority.value,
        status=TicketStatus.OPEN.value,
        idempotency_key=idempotency_key,
    )
    db.add(new_ticket)
    await db.commit()
    await db.refresh(new_ticket)

    # управляемый сбой после фактической записи в БД
    if x_fault_mode == "lost_write_response_once":
        raise HTTPException(
            status_code=502, detail="Simulated network drop after commit"
        )

    return TicketResponse(
        ticket_id=new_ticket.ticket_id,
        user_id=new_ticket.user_id,
        tenant_id=new_ticket.tenant_id,
        service_id=ServiceId(new_ticket.service_id),
        subject=new_ticket.subject,
        description=new_ticket.description,
        priority=TicketPriority(new_ticket.priority),
        status=TicketStatus(new_ticket.status),
    )
