"""The live stream goes straight to this server, where the cookie of the web site is not sent. So the web site asks for
a ticket, and the ticket opens the stream: once, and within half a minute."""

import secrets
from datetime import timedelta
from urllib.parse import urlencode
from uuid import UUID

from django.db import connection

from thaman.common.clock import now
from thaman.contract.desk import StreamTicket
from thaman.desks.models import Desk, Ticket
from thaman.desks.visits import hash_of
from thaman.env import get_env

LASTS = timedelta(seconds=30)
PATH = "/api/v1/stream"


def new_ticket(desk_id: UUID) -> StreamTicket:
    token = secrets.token_urlsafe(24)
    Ticket.objects.create(token_hash=hash_of(token), desk_id=desk_id, expires_at=now() + LASTS)
    address = f"{get_env().public_url.rstrip('/')}{PATH}?{urlencode({'ticket': token})}"
    return StreamTicket(url=address, expires_in_seconds=int(LASTS.total_seconds()))


def use_ticket(token: str) -> Desk | None:
    """Tears the ticket: of two readers with the same one only one gets in."""
    with connection.cursor() as cursor:
        cursor.execute(
            "DELETE FROM ticket WHERE token_hash = %s RETURNING desk_id, expires_at", [hash_of(token)]
        )
        row = cursor.fetchone()
    if row is None or row[1] < now():
        return None
    return Desk.objects.filter(pk=row[0]).first()
