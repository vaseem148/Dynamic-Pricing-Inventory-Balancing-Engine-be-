"""Every operation of the API, called by every role, by somebody from another desk, by nobody, and in the night."""

import json
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import product
from typing import Any

import pytest
from django.db import transaction
from django.test import Client

from tests.service.conftest import ORIGIN, Visitor, Visits
from tests.service.document import document
from tests.service.evening import end_day, fill
from thaman.common.market_day import LAST_DAY, ONE_DAY
from thaman.contract.desk import Role
from thaman.desk import ask
from thaman.desks.models import (
    Desk,
    Experiment,
    Label,
    LabRun,
    Lorry,
    Markdown,
    PriceChange,
    Proposal,
    SalesDay,
)
from thaman.desks.usual import USUAL_RULES

ALL: tuple[Role, ...] = ("analyst", "manager", "store", "viewer")
MANAGER: tuple[Role, ...] = ("manager",)
PREPARES: tuple[Role, ...] = ("analyst", "manager")
IN_THE_STORE: tuple[Role, ...] = ("manager", "store")
OPEN = ("health", "signIn")  # the only two for which nobody has to be signed in


@dataclass(frozen=True, slots=True)
class Operation:
    """`{proposal}` and the like stand for a thing of the desk; a store manager is the one of the store it is in."""

    name: str
    method: str
    path: str
    body: Any = None
    may: tuple[Role, ...] = ALL
    decides: bool = False  # not possible while the night is worked out, nor when the market is over


def yes(*things: str) -> dict[str, Any]:
    return {"ids": [f"{{{thing}}}" for thing in things], "decision": "approve"}


TRY = {"product_id": 18, "b_fils": 695, "days": 14}
OPERATIONS = [
    Operation("health", "GET", "/health"),
    Operation("signIn", "POST", "/session", {"role": "viewer"}),
    Operation("me", "GET", "/session"),
    Operation("changeRole", "PUT", "/session", {"role": "viewer"}),
    Operation("signOut", "DELETE", "/session"),
    Operation("startAgain", "POST", "/session/fresh"),
    Operation("setClock", "PUT", "/clock", {"playing": True}),
    Operation("nextDay", "POST", "/clock/next"),
    Operation("streamTicket", "POST", "/stream/ticket"),
    Operation("today", "GET", "/today"),
    Operation("catalogue", "GET", "/catalogue"),
    Operation("products", "GET", "/products"),
    Operation("product", "GET", "/products/18"),
    Operation("calendar", "GET", "/calendar"),
    Operation("truth", "GET", "/truth"),
    Operation("proposals", "GET", "/proposals"),
    Operation("proposal", "GET", "/proposals/{proposal}"),
    Operation("suggestPrice", "PUT", "/proposals/{proposal}/price", {"price_fils": 995}, PREPARES, True),
    Operation("decideProposals", "POST", "/proposals/decide", yes("proposal"), MANAGER, True),
    Operation("changes", "GET", "/changes"),
    Operation("takeBack", "POST", "/changes/{change}/take-back", {}, MANAGER, True),
    Operation("labels", "GET", "/labels"),
    Operation("storeLabels", "GET", "/labels/{store}"),
    Operation("mendLabels", "POST", "/labels/{store}/mend", {}, IN_THE_STORE, True),
    Operation("tillsFile", "GET", "/exports/tills.csv?store_id={store}"),
    Operation("shopFeed", "GET", "/exports/shop.json"),
    Operation("markdowns", "GET", "/markdowns?store_id={store}"),
    Operation("markdown", "GET", "/markdowns/{markdown}"),
    Operation("decideMarkdowns", "POST", "/markdowns/decide", yes("markdown"), IN_THE_STORE, True),
    Operation("balance", "GET", "/balance"),
    Operation("decideLorries", "POST", "/balance/decide", yes("lorry"), IN_THE_STORE, True),
    Operation("experiments", "GET", "/experiments"),
    Operation("experiment", "GET", "/experiments/{experiment}"),
    Operation("planExperiment", "POST", "/experiments/plan", TRY, PREPARES),
    Operation("startExperiment", "POST", "/experiments", TRY, PREPARES),
    Operation("stopExperiment", "POST", "/experiments/{experiment}/stop", {"adopt_b": False}, PREPARES, True),
    Operation("lab", "GET", "/lab"),
    Operation(
        "startLabRun", "POST", "/lab/runs", {"strategies": ["thaman"], "weeks": 4, "markets": 1}, PREPARES
    ),
    Operation("labRun", "GET", "/lab/runs/{run}"),
    Operation("rules", "GET", "/rules"),
    Operation("changeRules", "PUT", "/rules", USUAL_RULES.model_dump(mode="json"), MANAGER, True),
    Operation("log", "GET", "/log"),
]


def test_the_table_has_every_operation_of_the_document() -> None:
    documented = {
        (operation["operationId"], method.upper())
        for methods in document()["paths"].values()
        for method, operation in methods.items()
    }
    assert {(one.name, one.method) for one in OPERATIONS} == documented


@pytest.fixture
def things(visit: Visits, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A desk with one of everything, all of it in or for one store."""
    monkeypatch.setattr(
        ask, "PATIENCE", -1
    )  # no worker is there to answer: 503, but the question was allowed
    desk = visit("manager").desk
    live = fill(desk)
    proposal = Proposal.objects.filter(desk=desk).order_by("-gain_fils")[0]
    PriceChange.objects.create(
        desk=desk,
        product_id=1,
        cluster_id=1,
        old_fils=500,
        new_fils=525,
        starts=desk.day,
        decided_on=desk.day,
        by="Omar Siddiqui",
        proposal=proposal,
    )
    end_day(desk, live)
    lorry = Lorry.objects.filter(desk=desk, state="open")[0]
    store_id = lorry.from_store_id
    experiment = Experiment.objects.create(
        desk=desk,
        product_id=2,
        a_fils=500,
        a_by_cluster=[500] * 4,
        b_fils=525,
        pairs=[[1, 5]],
        starts=desk.day,
        days=14,
        state="running",
        promised_fils=1,
        promised_low_fils=0,
        promised_high_fils=2,
        started_by="Layla Haddad",
    )
    Label.objects.create(
        desk=desk,
        store_id=store_id,
        product_id=1,
        shows_fils=500,
        should_fils=525,
        till_fils=500,
        since=desk.day - ONE_DAY,
    )
    run = LabRun.objects.create(
        desk=desk,
        weeks=4,
        markets=1,
        strategies=["thaman"],
        least_margin_percent=8,
        largest_step_percent=10,
    )
    return {
        "desk": desk,
        "store": store_id,
        "proposal": Proposal.objects.filter(desk=desk, state="open")[0].pk,
        "change": PriceChange.objects.get(desk=desk).pk,
        "markdown": Markdown.objects.filter(desk=desk, state="open", store_id=store_id)[0].pk,
        "lorry": lorry.pk,
        "experiment": experiment.pk,
        "run": run.pk,
    }


def fill_in(template: Any, things: dict[str, Any]) -> Any:
    if isinstance(template, dict):
        return {name: fill_in(value, things) for name, value in template.items()}
    if isinstance(template, list):
        return [fill_in(value, things) for value in template]
    if isinstance(template, str) and template.startswith("{") and template.endswith("}"):
        return things[template[1:-1]]
    return template.format(**things) if isinstance(template, str) else template


def call(visitor: Visitor, one: Operation, things: dict[str, Any]) -> Any:
    """Every call finds the desk and the browser as they were: what the one before it has done is undone."""
    path, body = fill_in(one.path, things), fill_in(one.body, things)
    client = Client()
    client.cookies.load(visitor.client.cookies)
    again = replace(visitor, client=client)
    with transaction.atomic():
        answer = again.get(path) if one.method == "GET" else again._send(one.method, path, body)
        transaction.set_rollback(True)
    return answer


def calls(things: dict[str, Any], visit: Visits) -> Iterator[tuple[Operation, Role, Any]]:
    people = {
        role: visit(role, desk=things["desk"], store_id=things["store"] if role == "store" else None)
        for role in ALL
    }
    for one, role in product(OPERATIONS, ALL):
        yield one, role, call(people[role], one, things)


def test_every_role_may_do_what_the_table_says(things: dict[str, Any], visit: Visits) -> None:
    wrong = []
    for one, role, answer in calls(things, visit):
        if role in one.may:
            if answer.status_code in {401, 403, 404}:
                wrong.append((one.name, role, answer.status_code, answer.content[:200]))
        elif (answer.status_code, answer.json()["code"]) != (403, "not_allowed"):
            wrong.append((one.name, role, answer.status_code, "should be refused"))
    assert wrong == []


def test_nobody_gets_in_without_a_session(things: dict[str, Any]) -> None:
    for one in OPERATIONS:
        if one.name in OPEN:
            continue
        nobody = Visitor(Client(), things["desk"], "viewer")
        answer = call(nobody, one, things)
        assert (one.name, answer.status_code) == (one.name, 401)


def test_a_write_from_another_web_site_is_refused(things: dict[str, Any], visit: Visits) -> None:
    manager = visit("manager", desk=things["desk"])
    for one in OPERATIONS:
        if one.method == "GET":
            continue
        answer = manager.client.generic(
            one.method,
            f"/api/v1{fill_in(one.path, things)}",
            json.dumps(fill_in(one.body, things)),
            content_type="application/json",
            headers={"Origin": ORIGIN + ".example"},
        )
        assert (one.name, answer.status_code, answer.json()["code"]) == (one.name, 403, "wrong_origin")


def test_the_things_of_another_desk_are_not_there(things: dict[str, Any], visit: Visits) -> None:
    """Not a word about whether they exist, and nothing happens to them."""
    stranger = visit("manager")
    ids = ("{proposal}", "{change}", "{markdown}", "{lorry}", "{experiment}", "{run}")
    looked = 0
    for one in OPERATIONS:
        if one.body and "ids" in one.body:
            told = call(stranger, one, things).json()
            assert [each["problem"] for each in told["results"]] == ["not_found"], one.name
        elif any(thing in one.path for thing in ids):
            answer = call(stranger, one, things)
            assert (one.name, answer.status_code, answer.json()["code"]) == (one.name, 404, "not_found")
        else:
            continue
        looked += 1
    assert looked == 10


def test_a_store_manager_and_the_things_of_another_store(things: dict[str, Any], visit: Visits) -> None:
    lorry = Lorry.objects.get(pk=things["lorry"])
    other = next(store for store in range(1, 21) if store not in {lorry.from_store_id, lorry.to_store_id})
    keeper = visit("store", desk=things["desk"], store_id=other)
    looked = set()
    for one in OPERATIONS:
        if one.name in {"decideMarkdowns", "decideLorries"}:
            told = call(keeper, one, things).json()
            assert [each["problem"] for each in told["results"]] == ["not_yours"], one.name
        elif "{store}" in one.path or "{markdown}" in one.path:
            answer = call(keeper, one, things)
            assert (one.name, answer.status_code, answer.json()["code"]) == (one.name, 403, "not_your_store")
        else:
            continue
        looked.add(one.name)
    assert looked == {
        "storeLabels",
        "mendLabels",
        "tillsFile",
        "markdowns",
        "markdown",
        "decideMarkdowns",
        "decideLorries",
    }


def _all_days_have_passed(desk: Desk) -> None:
    """Each like the first one."""
    row = SalesDay.objects.get(desk=desk)
    while row.day < LAST_DAY:
        row.pk, row.day = None, row.day + ONE_DAY
        row.save()


@pytest.mark.parametrize(
    ("state", "code"),
    [({"closing": True}, "too_late"), ({"day": LAST_DAY + ONE_DAY}, "market_over")],
)
def test_when_nothing_can_be_decided(
    things: dict[str, Any], visit: Visits, state: dict[str, Any], code: str
) -> None:
    """In the night, and when the market is over. Looking is possible at any time."""
    Desk.objects.filter(pk=things["desk"].pk).update(**state)
    if "day" in state:
        _all_days_have_passed(things["desk"])
    manager = visit("manager", desk=things["desk"])
    for one in OPERATIONS:
        answer = call(manager, one, things)
        if one.decides:
            assert (one.name, answer.status_code, answer.json()["code"]) == (one.name, 409, code)
        elif one.method == "GET":
            assert (one.name, answer.status_code) == (one.name, 200)


def test_the_table_names_who_may_write() -> None:
    """Whoever only looks changes nothing but the own visit."""
    own = {"signIn", "changeRole", "signOut", "startAgain", "setClock", "nextDay", "streamTicket"}
    writes = {one.name for one in OPERATIONS if one.method != "GET"}
    assert {one.name for one in OPERATIONS if one.method != "GET" and "viewer" in one.may} == own
    assert {one.name for one in OPERATIONS if one.decides} | own | {
        "planExperiment",
        "startExperiment",  # asks the worker first; then the desk is locked like for any decision
        "startLabRun",  # about other markets, so it may be started at any time
    } == writes
