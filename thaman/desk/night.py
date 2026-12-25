"""What becomes of the decisions when a day ends. Worker only: loads the science.

The night of a desk (thaman/night/close.py) calls these functions in its transaction, with the desk locked, in this
order; `day` is the day that is over and `morning` the one after it:

    markdowns_for, moves_for   what was decided for the day, for the shoppers
    day_is_over                what came of it: experiments read, lorries arrived, plans and proposals that are over
    goes_on_the_shelf          the prices of the next morning, store by store
    prepare                    what can be decided on that morning
"""

from collections.abc import Collection, Iterable, Mapping, Sequence
from datetime import date
from typing import Any, Protocol

import numpy as np

from science.catalogue import catalogue
from science.catalogue.arrays import shelf
from science.types import (
    AGES,
    HISTORY_WEEKS,
    BalancePlan,
    Books,
    ExperimentReading,
    ExperimentSetup,
    Ints,
    K,
    Learned,
    MarkdownPlan,
    Move,
    PriceProposal,
    Range,
    S,
    SalesDay,
)
from science.types import Rules as ScienceRules
from thaman.common.market_day import LAST_DAY, ONE_DAY, date_of, day_of
from thaman.common.rows import add, add_or_renew
from thaman.contract.rules import Rules
from thaman.desk import shapes
from thaman.desk.experiments import GOING, note_the_end
from thaman.desks.models import (
    Balance,
    Desk,
    Experiment,
    ExperimentDay,
    Lorry,
    Markdown,
    PriceChange,
    ProductNow,
    Proposal,
    StockCase,
)


class Science(Protocol):
    """What a night asks of science.live.Live."""

    books: Books
    learned: Learned | None

    def stock(self) -> tuple[Ints, Ints]: ...

    def propose_prices(
        self, rules: ScienceRules, weekday: int, leave_out: Collection[tuple[int, int]] = ()
    ) -> tuple[PriceProposal, ...]: ...

    def past_prices(self, product: int, cluster: int) -> list[tuple[int, int, float]]: ...

    def plan_markdowns(
        self,
        rules: ScienceRules,
        floor: Ints | None = None,
        ceiling: Ints | None = None,
        price_fils: Ints | None = None,
    ) -> tuple[MarkdownPlan, ...]: ...

    def plan_lorries(self, rules: ScienceRules, price_fils: Ints | None = None) -> BalancePlan: ...

    def read_experiment(self, setup: ExperimentSetup) -> ExperimentReading: ...

    def gains_since(self, first_day: int, old_prices: Sequence[tuple[int, int, int]]) -> list[Range]: ...


# ---------------------------------------------------------------- what was decided for the day


class Plan(Protocol):
    """What the night needs of a row of `Markdown`. There are thousands, and whole rows take their time."""

    @property
    def pk(self) -> int: ...
    @property
    def store_id(self) -> int: ...
    @property
    def product_id(self) -> int: ...
    @property
    def last_day(self) -> date: ...
    @property
    def state(self) -> str: ...
    @property
    def steps(self) -> Any: ...
    @property
    def limit_percent(self) -> int | None: ...
    @property
    def decided_by(self) -> str | None: ...
    @property
    def decided_on(self) -> date | None: ...


def _plans(desk: Desk, day: date) -> "Iterable[Plan]":
    """The plans for packs that are still good on this day."""
    return Markdown.objects.filter(desk=desk, last_day__gte=day).values_list(
        "pk", "store_id", "product_id", "last_day", "steps", "limit_percent", *DECISION, named=True
    )


def _off_on(plan: Plan, day: date) -> int:
    """What a plan takes off on one day; nothing on a day without a step."""
    return next((int(step["percent_off"]) for step in plan.steps if step["day"] == day.isoformat()), 0)


def _place(plan: Plan, day: date) -> tuple[int, int, int]:
    """Where the packs of a plan are in the arrays of that day: row of the product, store, days they still have."""
    return int(shelf().fresh_row[plan.product_id - 1]), plan.store_id - 1, (plan.last_day - day).days


def _nothing_off() -> Ints:
    return np.zeros((shelf().fresh.size, S, AGES), dtype=np.int64)


def markdowns_for(desk: Desk, day: date) -> Ints:
    """F x S x A: what the approved plans take off on this day."""
    percent = _nothing_off()
    for plan in _plans(desk, day):
        if plan.state == "approved":
            percent[_place(plan, day)] = _off_on(plan, day)
    return percent


def moves_for(desk: Desk, day: date) -> tuple[Move, ...]:
    """What the approved lorries take with them in the night after this day."""
    going = Lorry.objects.filter(desk=desk, leaves=day, state__in=["approved", "on_the_road"]).order_by("pk")
    return tuple(
        Move(line["product_id"] - 1, lorry.from_store_id - 1, lorry.to_store_id - 1, line["units"])
        for lorry in going
        for line in lorry.lines
    )


# ---------------------------------------------------------------- what came of it


def day_is_over(desk: Desk, day: date, live: Science, sales: SalesDay) -> list[dict[str, Any]]:
    """Everything that waited for this day moves on. Gives back what is news, as columns of `News` without the desk and
    the day; whoever calls it stores that."""
    Proposal.objects.filter(desk=desk, state="open", starts__lte=day + ONE_DAY).update(state="expired")
    Markdown.objects.filter(desk=desk, state__in=["open", "approved"], last_day__lte=day).update(state="over")
    _count_the_gains(desk, day, live)
    return [*_lorries_are_there(desk, day, sales.moves), *_read_experiments(desk, day, live)]


def _count_the_gains(desk: Desk, day: date, live: Science) -> None:
    """What a price has earned more than the old one would have, counted anew after each whole week on the shelf, until
    a newer price takes its place. What its own group earned is told from the sales; what it left to other prices, or
    took from them, counts as in the gain of its proposal: without it every cut would look like a loss."""
    if live.learned is None:
        return
    newest = {}
    for one in PriceChange.objects.filter(desk=desk, state="on_shelf", starts__lte=day).order_by("pk"):
        newest[one.product_id, one.cluster_id] = one
    due: dict[date, list[PriceChange]] = {}
    for one in newest.values():
        if ((day - one.starts).days + 1) % 7 == 0:
            due.setdefault(one.starts, []).append(one)
    for starts, changes in due.items():
        old_prices = [(one.product_id - 1, one.cluster_id - 1, one.old_fils) for one in changes]
        for one, gain in zip(changes, live.gains_since(day_of(starts), old_prices), strict=True):
            besides = one.room_fils * (((day - starts).days + 1) // 7)
            one.gain_so_far = {name: fils + besides for name, fils in shapes.fils_range(gain).items()}
        PriceChange.objects.bulk_update(changes, ["gain_so_far"])


def _lorries_are_there(desk: Desk, day: date, moves: Iterable[Move]) -> list[dict[str, Any]]:
    """A lorry only took what was still on the shelf in the evening: its lines say what really came."""
    loaded = {(move.from_store + 1, move.to_store + 1, move.product + 1): move.units for move in moves}
    Lorry.objects.filter(desk=desk, state="open", leaves__lte=day).update(state="over")
    arrived = list(Lorry.objects.filter(desk=desk, state__in=["approved", "on_the_road"], leaves__lte=day))
    for lorry in arrived:
        lines = []
        for line in lorry.lines:
            units = loaded.get((lorry.from_store_id, lorry.to_store_id, line["product_id"]), 0)
            if units:
                share = units / line["units"]
                lines.append(
                    {
                        "product_id": line["product_id"],
                        "units": units,
                        "crates": shapes.amount(line["crates"] * share),
                        "gain_fils": shapes.whole(line["gain_fils"] * share),
                    }
                )
        lorry.lines = lines
        lorry.crates = shapes.amount(sum(line["crates"] for line in lines))
        lorry.gain_fils = sum(line["gain_fils"] for line in lines) - lorry.cost_fils
        lorry.state = "arrived"
    Lorry.objects.bulk_update(arrived, ["lines", "crates", "gain_fils", "state"])
    if not arrived:
        return []
    gain = sum(lorry.gain_fils for lorry in arrived)
    return [{"code": "lorries_arrived", "count": len(arrived), "fils": gain}]


def _read_experiments(desk: Desk, day: date, live: Science) -> list[dict[str, Any]]:
    """One more day of each running experiment. It ends after its planned days, or at once when it does harm."""
    news: list[dict[str, Any]] = []
    for one in Experiment.objects.filter(desk=desk, state="running", starts__lte=day):
        reading = live.read_experiment(shapes.experiment_setup(vars(one)))
        was_unclear = one.verdict == "too_early"
        for name, value in shapes.experiment_reading(reading).items():
            setattr(one, name, value)
        # What was shown on an earlier day stays as it was shown.
        ExperimentDay.objects.bulk_create(
            (ExperimentDay(experiment=one, **point) for point in shapes.experiment_points(reading)),
            ignore_conflicts=True,
        )
        if reading.stop_for_harm:
            one.state, one.stopped_by, one.adopted, one.ended_on = "stopped", "harm", False, day
        elif one.days_seen >= one.days:
            one.state, one.ended_on = "finished", day
        one.save()
        told = {"product_id": one.product_id, "experiment_id": one.pk, "fils": one.effect_fils}
        if reading.stop_for_harm:
            note_the_end(desk, None, one, "harm")
            news.append({**told, "code": "experiment_stopped", "count": one.days_seen})
        elif was_unclear and one.verdict != "too_early":
            news.append({**told, "code": "experiment_clear", "count": one.days_seen})
    return news


# ---------------------------------------------------------------- the prices of the morning


def goes_on_the_shelf(desk: Desk, morning: date) -> dict[tuple[int, int], int]:
    """Planned changes and take-backs become the price of their cluster, experiments begin, and the price of the cluster
    returns to the stores that tried another one for an experiment that is over. The price of a cluster itself only
    changes through a change: it is `new_fils` of the changes that are on the shelf since this morning.

    Gives back the labels that have to show another price, by product and store, and counts them for each change."""
    changes = {
        (one.product_id, one.cluster_id): one
        for one in PriceChange.objects.filter(desk=desk, state="planned", starts__lte=morning)
    }
    mine = Experiment.objects.filter(desk=desk)
    begins = list(mine.filter(state="planned", starts__lte=morning))
    over = list(mine.filter(ended_on=morning - ONE_DAY))
    running = {one.product_id: one for one in [*mine.filter(state="running"), *begins]}
    products = {product for product, _ in changes} | {one.product_id for one in [*begins, *over]}

    found: dict[tuple[int, int], int] = {}
    labels = dict.fromkeys(changes, 0)
    stores = catalogue().stores
    for now in ProductNow.objects.filter(desk=desk, product_id__in=products).order_by("product_id"):
        trying = running.get(now.product_id)
        tried_in = set() if trying is None else {b_store for _, b_store in trying.pairs}
        for store, shows in zip(stores, now.store_prices_fils, strict=True):
            place = (now.product_id, store.cluster_id)
            price = changes[place].new_fils if place in changes else now.prices_fils[store.cluster_id - 1]
            if trying is not None and store.id in tried_in:
                price = trying.b_fils
            if price != shows:
                found[now.product_id, store.id] = price
                if place in changes:
                    labels[place] += 1

    for place, change in changes.items():
        change.state, change.labels = "on_shelf", labels[place]
    PriceChange.objects.bulk_update(changes.values(), ["state", "labels"])
    mine.filter(pk__in=[one.pk for one in begins]).update(state="running")
    return found


# ---------------------------------------------------------------- what can be decided in the morning


def prepare(desk: Desk, morning: date, live: Science, prices: Ints | None = None) -> None:
    """Proposals, plans for fresh packs and lorries for one morning. `prices` (J x S) are the ones on the shelf on that
    morning; without them, those of the day before."""
    rules = shapes.science_rules(Rules(**desk.rules))
    if (
        morning < LAST_DAY
    ):  # a price for the day after the last one, or a lorry in its night, would help nobody
        _propose(desk, morning, live, rules)
    moving = _balance(desk, morning, live, rules, prices)
    _plan_markdowns(desk, morning, live, rules, prices, moving)


def _propose(desk: Desk, morning: date, live: Science, rules: ScienceRules) -> None:
    """New prices for the categories whose review day is the day after. A product in an experiment is left out, and so
    is a price that changes just now: the books, from which the science reads today's price, do not know it yet."""
    starts = morning + ONE_DAY
    in_experiments = Experiment.objects.filter(desk=desk, state__in=GOING).values_list(
        "product_id", flat=True
    )
    changing = (
        PriceChange.objects.filter(desk=desk, starts__gte=morning)
        .exclude(state="taken_back")
        .values_list("product_id", "cluster_id")
    )
    stay = {(product_id - 1, cluster_id - 1) for product_id, cluster_id in changing}
    stay |= {(product_id - 1, cluster) for product_id in in_experiments for cluster in range(K)}
    today = live.books.days - 1
    costs, rivals = live.books.cost_fils[:, today].tolist(), live.books.rival_fils[:, :, today].T.tolist()
    rows = []
    for found in live.propose_prices(rules, starts.isoweekday(), stay):
        columns = shapes.proposal(
            found,
            starts=starts,
            cost_fils=costs[found.product],
            rivals_fils=rivals[found.product],
            **_learned_from(live.learned, found.product, found.cluster),
        )
        columns["details"]["past"] = [
            {
                "starts": date_of(first_day).isoformat(),
                "price_fils": price,
                "units_per_week": shapes.amount(units),
            }
            for first_day, price, units in live.past_prices(found.product, found.cluster)
        ]
        rows.append({"desk_id": desk.pk, "made_on": morning, **columns})
    add(Proposal, rows)


def _learned_from(learned: Learned | None, product: int, cluster: int) -> dict[str, int]:
    if learned is None:
        return {"weeks_seen": HISTORY_WEEKS, "prices_seen": 1}
    return {"weeks_seen": learned.weeks_seen, "prices_seen": int(learned.prices_seen[product, cluster])}


def _balance(
    desk: Desk, morning: date, live: Science, rules: ScienceRules, prices: Ints | None
) -> dict[tuple[int, int], int]:
    """The stock of this morning and the lorries that could leave tonight. Gives back what other stores would make of
    the packs that are too many, by product and store."""
    plan = live.plan_lorries(rules, price_fils=prices)
    if morning < LAST_DAY:
        add(Lorry, [{"desk_id": desk.pk, **one} for one in shapes.lorries(plan, leaves=morning)])
    cases = shapes.stock_cases(plan)
    StockCase.objects.filter(desk=desk).delete()
    add(StockCase, [{"desk_id": desk.pk, **one} for one in cases])
    Balance.objects.update_or_create(
        desk=desk,
        defaults={
            "stores": shapes.store_stock(plan),
            "empty_percent": shapes.percent(plan.empty_percent),
            "empty_without_percent": shapes.percent(plan.empty_without_percent),
        },
    )
    return {
        (one["product_id"], one["store_id"]): one["move_fils"]
        for one in cases
        if one["move_fils"] is not None
    }


def _plan_markdowns(
    desk: Desk,
    morning: date,
    live: Science,
    rules: ScienceRules,
    prices: Ints | None,
    moving: Mapping[tuple[int, int], int],
) -> None:
    """New plans for new packs. An approved plan is read again with the packs that are left: it may change its steps,
    but never takes less off than yesterday and never more than was approved. A rejected one stays rejected. A new plan
    that only waits is nothing to say yes to: it comes on the first morning on which it takes something off. And a small
    one is routine: it is carried out without a question, and only the others wait for a person."""
    yesterday = morning - ONE_DAY
    known = {(one.store_id, one.product_id, one.last_day): one for one in _plans(desk, morning)}
    floor = _nothing_off()
    ceiling = floor + rules.largest_markdown_percent
    for plan in known.values():
        if plan.state == "approved":
            place = _place(plan, morning)
            floor[place] = _off_on(plan, yesterday)
            ceiling[place] = max(plan.limit_percent or 0, int(floor[place]))
    rows = []
    for found in live.plan_markdowns(rules, floor=floor, ceiling=ceiling, price_fils=prices):
        columns = shapes.markdown(found, moving_instead_fils=moving.get((found.product + 1, found.store + 1)))
        packs = (columns["store_id"], columns["product_id"], columns["last_day"])
        only_waits = not any(step["percent_off"] for step in columns["steps"])
        if only_waits and (packs not in known or known[packs].state != "approved"):
            continue
        row = known.pop(packs, None)
        if row is not None and row.state == "rejected":
            continue
        if row is not None and row.state == "approved":  # somebody has said yes to this much, and not to more
            columns["limit_percent"] = row.limit_percent
            decision = {"state": row.state, "decided_by": row.decided_by, "decided_on": row.decided_on}
        elif columns["gain_over_nothing_fils"] < ROUTINE_BELOW_FILS:
            decision = {"state": "approved", "decided_by": BY_ITSELF, "decided_on": morning}
        else:
            decision = {"state": "open", "decided_by": None, "decided_on": None}
        rows.append({"desk_id": desk.pk, "made_on": morning, **columns, **decision})
    # A plan that is known already gets the numbers of this morning and keeps what was decided about it.
    unique = ("desk", "store_id", "product_id", "last_day")
    add_or_renew(Markdown, rows, unique=unique, renew=("made_on", *DECISION, *_NUMBERS))
    _without_a_plan(known.values(), morning, live.stock()[1])


# Of some 740 new plans a day 610 are worth less than this against doing nothing, and all these together about half of
# the money. Nobody reads 740 plans, and none of it should be lost: so the small ones go to the shelf by themselves, as
# if somebody had said yes. On the same day they can be undone like every other yes.
ROUTINE_BELOW_FILS = 2_000
BY_ITSELF = "Thaman"

DECISION = ("state", "decided_by", "decided_on")
_NUMBERS = (
    "units",
    "price_fils",
    "steps",
    "money_fils",
    "gain_over_nothing_fils",
    "gain_over_usual_fils",
    "limit_percent",
    "details",
)


def _without_a_plan(rows: Iterable[Plan], morning: date, fresh_stock: Ints) -> None:
    """The packs are sold, or nothing has to come off them any more. An approved plan goes on while there are packs:
    what was reduced yesterday does not become dearer today."""
    over = []
    for one in rows:
        packs = int(fresh_stock[_place(one, morning)])
        if one.state == "open" or (one.state == "approved" and packs == 0):
            over.append(one.pk)
        elif one.state == "approved":
            steps = [step for step in one.steps if step["day"] >= morning.isoformat()]
            Markdown.objects.filter(pk=one.pk).update(units=packs, made_on=morning, steps=steps)
    Markdown.objects.filter(pk__in=over).update(state="over")
