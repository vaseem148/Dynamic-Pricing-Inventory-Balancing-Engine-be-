"""Signing in, roles, the clock and the live stream."""

from django.http import HttpRequest, HttpResponse
from ninja import Router, Status

from thaman.common.limits import take
from thaman.common.visitor import address_key
from thaman.contract.common import ProblemDocument
from thaman.contract.desk import Clock, Me, SetClock, SignIn, StreamTicket
from thaman.desks import clock, sessions
from thaman.desks.opening import template
from thaman.desks.visits import Visit, check_origin, current, find, forget_cookie, set_cookie
from thaman.routes import REFUSED
from thaman.stream.ticket import new_ticket

router = Router(tags=["desk"])

NEW_DESKS_AN_HOUR = 20


def _count_a_new_desk(request: HttpRequest) -> None:
    template()  # whoever only waits until the server is awake has not opened anything
    take(
        f"desk {address_key(request)}",
        limit=NEW_DESKS_AN_HOUR,
        seconds=3600,
        detail="Many desks were opened from here in the last hour. Please try again later.",
    )


def _me(visit: Visit) -> Me:
    return Me(
        role=visit.role,
        name=visit.name,
        store_id=visit.store_id,
        may=visit.permissions,
        clock=clock.clock_of(visit.desk),
    )


@router.post("/session", response={201: Me, REFUSED: ProblemDocument}, operation_id="signIn", auth=None)
def sign_in(request: HttpRequest, response: HttpResponse, body: SignIn) -> Status[Me]:
    """Opens a desk of your own: the same market for everybody, and from then on your decisions only. A browser that has
    a desk already keeps it and only changes the role."""
    check_origin(request)
    store_id = sessions.store_of(body.role, body.store_id)
    known = find(request)
    if known is not None:
        clock.look(known.desk)
        return Status(201, _me(sessions.change_role(known, body.role, store_id)))
    _count_a_new_desk(request)
    visit, token = sessions.sign_in(body.role, store_id)
    set_cookie(response, token)
    return Status(201, _me(visit))


@router.get("/session", response={200: Me, REFUSED: ProblemDocument}, operation_id="me")
def me(request: HttpRequest) -> Me:
    """Who am I, what may I do, and what time is it in the market?"""
    return _me(current(request))


@router.put("/session", response={200: Me, REFUSED: ProblemDocument}, operation_id="changeRole")
def change_role(request: HttpRequest, body: SignIn) -> Me:
    """Looks at the same desk as somebody else."""
    store_id = sessions.store_of(body.role, body.store_id)
    return _me(sessions.change_role(current(request), body.role, store_id))


@router.delete("/session", response={204: None, REFUSED: ProblemDocument}, operation_id="signOut")
def sign_out(request: HttpRequest, response: HttpResponse) -> Status[None]:
    """Ends the visit in this browser, and throws its desk away."""
    sessions.sign_out(current(request))
    forget_cookie(response)
    return Status(204, None)


@router.post("/session/fresh", response={200: Me, REFUSED: ProblemDocument}, operation_id="startAgain")
def start_again(request: HttpRequest) -> Me:
    """Throws this desk away and starts at the first day."""
    _count_a_new_desk(request)
    return _me(sessions.start_again(current(request)))


@router.put("/clock", response={200: Clock, REFUSED: ProblemDocument}, operation_id="setClock")
def set_clock(request: HttpRequest, body: SetClock) -> Clock:
    """Lets the day pass, or stops it."""
    return clock.clock_of(clock.set_playing(current(request).desk.pk, body.playing))


@router.post("/clock/next", response={202: Clock, REFUSED: ProblemDocument}, operation_id="nextDay")
def next_day(request: HttpRequest) -> Status[Clock]:
    """Ends the day now. The night is worked out in the background; the stream says when it is over."""
    return Status(202, clock.clock_of(clock.end_day(current(request).desk.pk)))


@router.post(
    "/stream/ticket", response={200: StreamTicket, REFUSED: ProblemDocument}, operation_id="streamTicket"
)
def stream_ticket(request: HttpRequest) -> StreamTicket:
    """A one-time address for the live stream."""
    return new_ticket(current(request).desk.pk)
