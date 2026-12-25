"""The two weeks before a visitor comes. The made-up staff decide, day by day, with the same functions that a visitor
uses, so what a visitor finds is a real history: every price on the shelf has had its proposal, its yes and its line in
the log. What they choose follows from the numbers and from dice that are fixed by the day, so it is always the same."""

from collections import defaultdict
from collections.abc import Iterator
from datetime import timedelta
from hashlib import blake2b

import structlog
from django.db.models import Sum

from science.catalogue import catalogue
from science.decide.experiments import NoExperiment
from science.ladder import nearest
from thaman.common.market_day import FIRST_DAY, ONE_DAY, day_of
from thaman.common.problems import Problem
from thaman.contract.balance import DecideLorries
from thaman.contract.desk import Role
from thaman.contract.experiments import PlanExperiment, StopExperiment
from thaman.contract.fresh import DecideMarkdowns
from thaman.contract.prices import DecideProposals, ReasonCode, SuggestPrice, TakeBack
from thaman.contract.shelf import MendLabels
from thaman.desk import answers, balance, changes, experiments, markdowns, proposals
from thaman.desks import shelf
from thaman.desks.models import (
    Desk,
    Experiment,
    Label,
    Lorry,
    Markdown,
    News,
    PriceChange,
    ProductNow,
    Proposal,
    Question,
)
from thaman.desks.visits import Visit
from thaman.night.memory import live_of

trace = structlog.get_logger()

AT_ONCE = 500  # ids in one request
NOTES: dict[ReasonCode, str] = {
    "customer_trust": "Everybody knows this price by heart. Not such a rise in one step.",
    "too_risky": "The range is too wide for me. Try it in a few stores first.",
    "supplier_talks": "We talk to the supplier about the cost this week.",
}
EXPERIMENTS = {0: 14, 6: 28}  # day of the start, and for how many days
LOOKED_AT = 50  # products for an experiment, the ones that are sold most
TRIED = (0.9, 1.1)  # as far as the rules allow: a small step has a small answer, and the noise stays the same
TAKES_ONE_BACK_ON = 10


def dice(*what: object) -> float:
    seed = blake2b(" ".join(map(str, what)).encode(), digest_size=8).digest()
    return int.from_bytes(seed, "big") / 2**64


def _as(desk: Desk, role: Role, store_id: int | None = None) -> Visit:
    return Visit(desk=desk, role=role, store_id=store_id, token_hash="")


def work(desk: Desk) -> None:
    """What they do on one day, before the shop closes."""
    number = (desk.day - FIRST_DAY).days
    _mend(desk)
    _finish_experiments(desk)
    if number in EXPERIMENTS:
        _start_experiment(desk, EXPERIMENTS[number])
    if number == TAKES_ONE_BACK_ON:
        _take_one_back(desk)
    _decide_prices(desk)
    _decide_markdowns(desk)
    _decide_lorries(desk)


def _decide_prices(desk: Desk) -> None:
    yes, no = [], defaultdict(list)
    for one in Proposal.objects.filter(desk=desk, state="open").defer("details").order_by("-gain_fils", "pk"):
        doubt = _doubt(one)
        if doubt is None:
            yes.append(one.pk)
        else:
            no[doubt].append(one.pk)
    manager = _as(desk, "manager")
    for ids in _pages(yes):
        proposals.decide(manager, DecideProposals(ids=ids, decision="approve"))
    for reason, ids in sorted(no.items()):
        body = DecideProposals(ids=ids, decision="reject", reason=reason, note=NOTES[reason])
        proposals.decide(manager, body)


def _doubt(one: Proposal) -> ReasonCode | None:
    known = catalogue().products[one.product_id - 1].known_value
    if known and one.new_fils > 1.05 * one.now_fils:
        return "customer_trust"
    if one.sure_percent < 80:
        return "too_risky"
    return "supplier_talks" if dice("price", one.starts, one.product_id, one.cluster_id) < 0.04 else None


def _decide_markdowns(desk: Desk) -> None:
    """The head office says yes for all stores; here and there a store manager knows better."""
    yes, no = [], defaultdict(list)
    plans = Markdown.objects.filter(desk=desk, state="open").order_by("pk")
    for pk, store_id, product_id, last_day in plans.values_list("pk", "store_id", "product_id", "last_day"):
        if dice("packs", store_id, product_id, last_day) < 0.005:
            no[store_id].append(pk)
        else:
            yes.append(pk)
    for store_id, ids in no.items():
        markdowns.decide(_as(desk, "store", store_id), DecideMarkdowns(ids=ids, decision="reject"))
    for ids in _pages(yes):
        markdowns.decide(_as(desk, "manager"), DecideMarkdowns(ids=ids, decision="approve"))


def _decide_lorries(desk: Desk) -> None:
    """All but the one that is worth least, now and then. On Saturday and Sunday nobody loads one: so there is something
    worth a drive on the Monday on which a visit begins."""
    if desk.day.weekday() >= 5:
        return
    ids = list(
        Lorry.objects.filter(desk=desk, state="open")
        .order_by("-gain_fils", "pk")
        .values_list("pk", flat=True)
    )
    if len(ids) > 2 and dice("lorry", desk.day) < 0.4:
        balance.decide(_as(desk, "manager"), DecideLorries(ids=[ids.pop()], decision="reject"))
    if ids:
        balance.decide(_as(desk, "manager"), DecideLorries(ids=ids[:100], decision="approve"))


def _mend(desk: Desk) -> None:
    silent = Label.objects.filter(desk=desk, answers_on_try=None, mended=False, since__lt=desk.day)
    for store_id in sorted(set(silent.values_list("store_id", flat=True))):
        if dice("labels", desk.day, store_id) < 0.8:
            shelf.mend(_as(desk, "store", store_id), store_id, MendLabels())


def _take_one_back(desk: Desk) -> None:
    """The change that has earned least so far."""
    rows = PriceChange.objects.filter(
        desk=desk, state="on_shelf", source="proposal", starts__lte=desk.day - timedelta(days=5)
    )
    worst = sorted(rows, key=lambda one: ((one.gain_so_far or {"value": 0})["value"], one.pk))
    for one in worst[:20]:
        try:
            note = "Regular customers asked about it at the till. Back to the old price."
            changes.take_back(_as(desk, "manager"), one.pk, TakeBack(reason="customer_trust", note=note))
        except Problem as problem:
            trace.debug("not_taken_back", why=problem.code)
        else:
            return


def _finish_experiments(desk: Desk) -> None:
    """Ten days are enough when the answer is clear."""
    clear = Experiment.objects.filter(
        desk=desk, state="running", verdict__in=["b_better", "a_better"], days_seen__gte=10
    )
    for one in clear.order_by("pk"):
        try:
            body = StopExperiment(adopt_b=one.verdict == "b_better")
            experiments.stop(_as(desk, "manager"), one.pk, body)
        except Problem as problem:
            trace.debug("not_stopped", why=problem.code)


def _start_experiment(desk: Desk, days: int) -> None:
    """Layla looks at what sells most and tries the price whose promise stands out most from the noise. The largest
    promise of all would be the wrong one: it comes from the busiest products, whose days differ most."""
    analyst = _as(desk, "analyst")
    for _, product_id, b_fils in sorted(_ideas(desk, days), reverse=True):
        asked = {"product_id": product_id, "b_fils": b_fils, "days": days}
        question, _ = Question.objects.get_or_create(desk=desk, day=desk.day, asked=asked)
        answers.answer(question.pk)  # here is the worker itself: nobody else has to be asked
        try:
            experiments.start(analyst, PlanExperiment(**asked))
        except Problem as problem:
            trace.debug("no_experiment", why=problem.code)
        else:
            return


def _ideas(desk: Desk, days: int) -> Iterator[tuple[float, int, int]]:
    """What a product promises with another price, measured by the least that can be seen in so many days; its id, and
    the price."""
    live, tomorrow = live_of(desk), day_of(desk.day + ONE_DAY)
    products = ProductNow.objects.filter(desk=desk).order_by("-units_last_week", "product_id")
    free = [row for row in products if catalogue().products[row.product_id - 1].permission is None]
    for row in free[:LOOKED_AT]:
        usual = sorted(row.prices_fils)[len(row.prices_fils) // 2]
        for step in TRIED:
            b_fils = int(nearest(usual * step))
            try:
                setup = live.set_up_experiment(row.product_id - 1, b_fils, tomorrow, days)
            except NoExperiment:
                continue
            yield setup.promised_fils.value / setup.smallest_visible_fils, row.product_id, b_fils


def prepare(desk: Desk) -> None:
    """The first morning of the visit: Layla has looked at the most valuable prices and wishes something else for two of
    them. Omar has not come yet."""
    analyst, left = _as(desk, "analyst"), 2
    for one in Proposal.objects.filter(desk=desk, state="open").order_by("-gain_fils", "pk")[:20]:
        between = [
            option["price_fils"]
            for option in one.details["options"]
            if min(one.now_fils, one.new_fils) < option["price_fils"] < max(one.now_fils, one.new_fils)
        ]
        if not between or not left:
            continue
        price = min(between, key=lambda fils: abs(fils - one.new_fils))
        try:
            note = "Half the way is enough a week before Ramadan. The rest can follow in spring."
            proposals.suggest(analyst, one.pk, SuggestPrice(price_fils=price, note=note))
        except Problem as problem:
            trace.debug("not_suggested", why=problem.code)
        else:
            left -= 1
    # The news of this morning was written before she came.
    worth = Proposal.objects.filter(desk=desk, state="open").aggregate(fils=Sum("gain_fils"))["fils"]
    News.objects.filter(desk=desk, day=desk.day, code="proposals_ready").update(fils=worth or 0)


def _pages(ids: list[int]) -> Iterator[list[int]]:
    return (ids[start : start + AT_ONCE] for start in range(0, len(ids), AT_ONCE))
