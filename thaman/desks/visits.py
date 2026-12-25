"""Who is asking. A visitor has a desk and looks at it in a role; the browser keeps a random token in a cookie that no
script can read, and the database only the SHA-256 of it.

In an operation: `visit = current(request)`, `visit.need("decide_prices")`, and `with open_day(visit) as desk:` around
everything that changes something."""

import hashlib
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from typing import cast, override

from django.db import transaction
from django.http import HttpRequest, HttpResponse
from ninja.security import APIKeyCookie

from thaman.common.clock import now
from thaman.common.market_day import LAST_DAY
from thaman.common.problems import Problem
from thaman.contract.desk import Permission, Role
from thaman.desks.clock import lock, look
from thaman.desks.models import Desk, Session
from thaman.desks.people import name_of
from thaman.desks.rights import RIGHTS
from thaman.env import get_env

COOKIE = "thaman_session"
LASTS = timedelta(days=7)


@dataclass(frozen=True, slots=True)
class Visit:
    desk: Desk  # as it was when the request came; lock it before changing anything
    role: Role
    store_id: int | None  # only of a store manager
    token_hash: str

    @property
    def name(self) -> str:
        return name_of(self.role, self.store_id)

    @property
    def permissions(self) -> list[Permission]:
        return list(RIGHTS[self.role])

    def may(self, permission: Permission) -> bool:
        return permission in RIGHTS[self.role]

    def need(self, permission: Permission) -> None:
        if not self.may(permission):
            raise Problem(403, "not_allowed", "Your role may not do this.")

    def need_store(self, store_id: int) -> None:
        """A store manager only sees and decides what belongs to the own store."""
        if self.store_id is not None and self.store_id != store_id:
            raise Problem(403, "not_your_store", "This belongs to another store.")


def current(request: HttpRequest) -> Visit:
    return cast(Visit, request.auth)  # type: ignore[attr-defined]


def check_origin(request: HttpRequest) -> None:
    """Writes come from our own web site only: a browser always says where a write comes from."""
    if request.method in {"GET", "HEAD", "OPTIONS"}:
        return
    if request.headers.get("Origin", "").rstrip("/") not in get_env().allowed_origins:
        raise Problem(403, "wrong_origin", "Requests that change something have to come from the web site.")


def hash_of(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def find(request: HttpRequest) -> Visit | None:
    """The visit that belongs to the cookie, if there is one and it has not ended."""
    token = request.COOKIES.get(COOKIE)
    if not token or len(token) > 100:
        return None
    session = Session.objects.select_related("desk").filter(pk=hash_of(token), expires_at__gt=now()).first()
    if session is None:
        return None
    return Visit(session.desk, cast(Role, session.role), session.store_id, session.token_hash)


class SignedIn(APIKeyCookie):
    """The key to every operation except the health check and signing in."""

    param_name = COOKIE

    def __init__(self) -> None:
        super().__init__(csrf=False)  # the origin of every write is checked instead

    @override
    def authenticate(self, request: HttpRequest, key: str | None) -> Visit:
        check_origin(request)
        visit = find(request)
        if visit is None:
            raise Problem(401, "not_signed_in", "Please sign in first.")
        look(visit.desk)
        return visit


def begin(desk: Desk, role: Role, store_id: int | None) -> tuple[Session, str]:
    """A new session, and the token for its cookie."""
    token = secrets.token_urlsafe(32)
    session = Session.objects.create(
        token_hash=hash_of(token), desk=desk, role=role, store_id=store_id, expires_at=now() + LASTS
    )
    return session, token


def set_cookie(response: HttpResponse, token: str) -> None:
    response.set_cookie(
        COOKIE,
        token,
        max_age=int(LASTS.total_seconds()),
        httponly=True,
        samesite="Lax",
        secure=get_env().is_production,
        path="/",
    )


def forget_cookie(response: HttpResponse) -> None:
    response.delete_cookie(COOKIE, path="/", samesite="Lax")


@contextmanager
def open_day(visit: Visit) -> Iterator[Desk]:
    """Around every decision: one transaction, with the desk locked first. So a decision is either in the night that
    begins at this moment, or it is refused with `too_late`; it is never lost. Two people who decide at the same moment
    do it one after the other, and the second one sees what the first one did."""
    too_late = Problem(409, "too_late", "The day is over. Tomorrow morning you can go on.")
    if visit.desk.closing:
        raise too_late  # at once: the night may hold the row for a second or two
    with transaction.atomic():
        desk = lock(visit.desk.pk)
        if desk.closing or desk.day != visit.desk.day:
            raise too_late
        if desk.day > LAST_DAY:
            raise Problem(
                409, "market_over", "The market has ended. Start again to go back to the first day."
            )
        yield desk
