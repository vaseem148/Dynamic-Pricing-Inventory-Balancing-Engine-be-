"""From the shapes of the science to the shapes of the contract, and back where something has to return.

The science counts products, stores and days from zero, has arrays and thinks in fractions. The pages have ids that
begin with one, dates, whole fils, and percentages that a person can read. This module is the only place where one
becomes the other. What comes out is what the tables keep: columns for what the lists show, and one JSON document, in
the shape of the contract, for what only a page shows.

The science is imported for the types only: nothing here loads NumPy, so that the web process may use it too.
"""

from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from typing import TYPE_CHECKING, Any

from science.catalogue import catalogue
from science.money import VAT_BP, net_of_vat
from thaman.common.market_day import date_of, day_of
from thaman.contract.rules import Rules

if TYPE_CHECKING:
    from science.types import (
        BalancePlan,
        Driver,
        ExperimentReading,
        ExperimentSetup,
        MarkdownPlan,
        PriceProposal,
        Range,
    )
    from science.types import Rules as ScienceRules

Fields = dict[str, Any]


# ---------------------------------------------------------------- numbers


def whole(value: float) -> int:
    """Money of a guess as whole fils, and never as minus zero."""
    return round(float(value))


def percent(value: float) -> float:
    return round(float(value), 1) + 0.0


def amount(value: float) -> float:
    """Packs, crates, days: one place behind the point is more than anybody can count."""
    return round(float(value), 1) + 0.0


def fils_range(range_: "Range") -> Fields:
    return {"value": whole(range_.value), "low": whole(range_.low), "high": whole(range_.high)}


def estimate(range_: "Range", places: int = 2) -> Fields:
    return {name: round(float(getattr(range_, name)), places) + 0.0 for name in ("value", "low", "high")}


def margin_percent(price_fils: int, cost_fils: int) -> float:
    """What is left of the price without VAT after the cost, in percent of the price without VAT."""
    net = price_fils * 10_000 / (10_000 + VAT_BP)
    return percent(100 * (net - cost_fils) / net)


def change_percent(now_fils: int, new_fils: int) -> float:
    return percent(100 * (new_fils - now_fils) / now_fils)


def profit_fils(units: float, price_fils: int, cost_fils: int) -> int:
    return whole(units * (net_of_vat(price_fils) - cost_fils))


# ---------------------------------------------------------------- the catalogue by id


def category_of(product_id: int) -> int:
    book = catalogue()
    return book.groups[book.products[product_id - 1].group_id - 1].category_id


def stores_of(cluster_id: int) -> tuple[int, ...]:
    return tuple(store.id for store in catalogue().stores if store.cluster_id == cluster_id)


def cluster_of(store_id: int) -> int:
    return catalogue().stores[store_id - 1].cluster_id


# ---------------------------------------------------------------- prices


def event_code(event: str | None) -> str | None:
    """The pages know the four parts of Ramadan as one."""
    if event is None:
        return None
    return "ramadan" if event.startswith("ramadan") else event


def driver(reason: "Driver") -> Fields:
    return {"code": reason.code, "value": amount(reason.value), "event": event_code(reason.event)}


def side_effects(neighbours: Iterable[tuple[int, float, int]]) -> list[Fields]:
    return [
        {"product_id": product + 1, "units_per_week": amount(units), "profit_fils": whole(profit)}
        for product, units, profit in neighbours
    ]


def proposal(
    found: "PriceProposal",
    *,
    starts: date,
    cost_fils: int,
    rivals_fils: Sequence[int],
    weeks_seen: int,
    prices_seen: int,
) -> Fields:
    """The row of a proposal. `rivals_fils` are the prices seen at the other shops, 0 where the product is not
    compared."""
    options = [
        {
            "price_fils": option.price_fils,
            "units": amount(option.units.value),
            "units_low": amount(option.units.low),
            "units_high": amount(option.units.high),
            "profit": fils_range(option.profit_fils),
            "gain": fils_range(option.gain_fils),
            "room_fils": option.room_fils,
            "visits_fils": option.visits_fils,
            "sure_percent": percent(option.sure_percent),
            "allowed": option.stopped_by is None,
            "stopped_by": option.stopped_by,
            # for the answer to a person who suggests this price; the contract does not know them
            "if_wrong": fils_range(option.if_wrong_fils),
            "neighbours": side_effects(option.neighbours),
        }
        for option in found.options
    ]
    drivers = [driver(reason) for reason in found.drivers]
    return {
        "product_id": found.product + 1,
        "category_id": category_of(found.product + 1),
        "cluster_id": found.cluster + 1,
        "now_fils": found.now_fils,
        "new_fils": found.new_fils,
        "cost_fils": cost_fils,
        "gain_fils": whole(found.gain_fils.value),
        "gain_low_fils": whole(found.gain_fils.low),
        "gain_high_fils": whole(found.gain_fils.high),
        "sure_percent": percent(found.sure_percent),
        "driver": drivers[0],
        "decided_by_rule": next((check.code for check in found.rules if check.decided), None),
        "starts": starts,
        "details": {
            "options": options,
            "reaction": estimate(found.reaction),
            "learned_from_weeks": weeks_seen,
            "learned_from_prices": prices_seen,
            "drivers": drivers,
            "rules": [
                {
                    "code": check.code,
                    "limit": round(float(check.limit), 1),
                    "value": round(float(check.value), 1) + 0.0,
                    "kept": check.kept,
                    "decided": check.decided,
                }
                for check in found.rules
            ],
            "neighbours": side_effects(found.neighbours),
            "rivals": [
                {"rival_id": rival, "price_fils": int(price)}
                for rival, price in enumerate(rivals_fils, 1)
                if price > 0
            ],
            "stock_days": amount(found.stock_days),
            "event": event_code(found.event),
            "if_wrong": fils_range(found.if_wrong_fils),
        },
    }


# ---------------------------------------------------------------- fresh packs


def markdown(plan: "MarkdownPlan", *, moving_instead_fils: int | None = None) -> Fields:
    """The row of a plan for the packs of one product with one last day in one store."""
    money = {way.code: whole(way.money_fils) for way in plan.ways}
    return {
        "store_id": plan.store + 1,
        "product_id": plan.product + 1,
        "units": plan.units,
        "last_day": date_of(plan.last_day),
        "price_fils": plan.price_fils,
        "steps": [
            {
                "day": date_of(step.day).isoformat(),
                "percent_off": step.percent_off,
                "price_fils": step.price_fils,
                "sold": amount(step.sold),
                "left": amount(step.left),
            }
            for step in plan.steps
        ],
        "money_fils": money["plan"],
        "gain_over_nothing_fils": money["plan"] - money["nothing"],
        "gain_over_usual_fils": money["plan"] - money["usual"],
        "limit_percent": plan.at_most_percent,
        "details": {
            "ways": [
                {
                    "code": way.code,
                    "money_fils": whole(way.money_fils),
                    "sold": amount(way.sold),
                    "thrown_away": amount(way.thrown_away),
                }
                for way in plan.ways
            ],
            "today": [
                {
                    "percent_off": step.percent_off,
                    "price_fils": step.price_fils,
                    "sold_today": amount(step.sold),
                    "money_fils": whole(money_fils),
                }
                for step, money_fils in zip(plan.today, plan.today_money_fils, strict=True)
            ],
            "left_at_the_end": chances(plan.left_at_the_end),
            "sold_per_day_normally": amount(plan.sold_per_day_normally),
            "moving_instead_fils": moving_instead_fils,
        },
    }


def chances(shares: Sequence[float]) -> list[Fields]:
    """The chance of 0, 1, 2 ... packs, without the long tail of what never happens."""
    kept = [{"left": left, "percent": percent(100 * share)} for left, share in enumerate(shares)]
    while len(kept) > 1 and kept[-1]["percent"] == 0:
        kept.pop()
    return kept


# ---------------------------------------------------------------- stock between stores


def lorries(plan: "BalancePlan", *, leaves: date) -> list[Fields]:
    return [
        {
            "from_store_id": lorry.from_store + 1,
            "to_store_id": lorry.to_store + 1,
            "kilometres": amount(lorry.kilometres),
            "crates": amount(lorry.crates),
            "crates_max": lorry.crates_max,
            "cost_fils": whole(lorry.cost_fils),
            "gain_fils": whole(lorry.gain_fils),
            "lines": [
                {
                    "product_id": line.product + 1,
                    "units": line.units,
                    "crates": amount(line.crates),
                    "gain_fils": whole(line.gain_fils),
                }
                for line in lorry.lines
            ],
            "leaves": leaves,
        }
        for lorry in plan.lorries
    ]


def stock_cases(plan: "BalancePlan") -> list[Fields]:
    return [
        {
            "product_id": case.product + 1,
            "store_id": case.store + 1,
            "units": case.units,
            "move_to_store_id": None if case.move_to is None else case.move_to + 1,
            "move_fils": None if case.move_fils is None else whole(case.move_fils),
            "mark_down_fils": whole(case.mark_down_fils),
            "wait_fils": whole(case.wait_fils),
            "choice": case.choice,
        }
        for case in plan.cases
    ]


def store_stock(plan: "BalancePlan") -> list[Fields]:
    return [
        {"store_id": store, "too_much": int(much), "short": int(short), "worth_fils": whole(worth)}
        for store, (much, short, worth) in enumerate(
            zip(plan.too_much.tolist(), plan.short.tolist(), plan.worth_fils.tolist(), strict=True), 1
        )
    ]


# ---------------------------------------------------------------- experiments


def experiment(setup: "ExperimentSetup") -> Fields:
    """The row of an experiment. The price of A is kept for each cluster, since it is not the same everywhere; the
    pages show the one of most stores that keep it."""
    a_by_cluster = [int(price) for price in setup.a_fils]
    a_stores = [a_by_cluster[cluster_of(a_store + 1) - 1] for a_store, _ in setup.pairs]
    return {
        "product_id": setup.product + 1,
        "a_fils": max(sorted(set(a_stores)), key=a_stores.count),
        "a_by_cluster": a_by_cluster,
        "b_fils": setup.b_fils,
        "pairs": [[a_store + 1, b_store + 1] for a_store, b_store in setup.pairs],
        "starts": date_of(setup.first_day),
        "days": setup.days,
        "promised_fils": whole(setup.promised_fils.value),
        "promised_low_fils": whole(setup.promised_fils.low),
        "promised_high_fils": whole(setup.promised_fils.high),
        "visible_after_days": setup.visible_after_days,
        "smallest_visible_fils": whole(setup.smallest_visible_fils),
    }


def experiment_setup(row: Mapping[str, Any]) -> "ExperimentSetup":
    """Back from the row to the science, which reads the experiment again every night. Worker only: loads NumPy."""
    import numpy as np

    from science.types import ExperimentSetup, Range

    return ExperimentSetup(
        product=row["product_id"] - 1,
        a_fils=np.array(row["a_by_cluster"], dtype=np.int64),
        b_fils=row["b_fils"],
        pairs=tuple((a_store - 1, b_store - 1) for a_store, b_store in row["pairs"]),
        first_day=day_of(row["starts"]),
        days=row["days"],
        promised_fils=Range(row["promised_fils"], row["promised_low_fils"], row["promised_high_fils"]),
        visible_after_days=row["visible_after_days"],
        smallest_visible_fils=row["smallest_visible_fils"],
    )


def experiment_points(reading: "ExperimentReading") -> list[Fields]:
    return [
        {
            "day": point.day,
            "effect_fils": whole(point.effect_fils),
            "low_fils": whole(point.low_fils),
            "high_fils": whole(point.high_fils),
            "single_low_fils": whole(point.single_low_fils),
            "single_high_fils": whole(point.single_high_fils),
        }
        for point in reading.points
    ]


def experiment_reading(reading: "ExperimentReading") -> Fields:
    """What is known after the last day."""
    last = reading.points[-1] if reading.points else None
    return {
        "days_seen": len(reading.points),
        "effect_fils": None if last is None else whole(last.effect_fils),
        "effect_low_fils": None if last is None else whole(last.low_fils),
        "effect_high_fils": None if last is None else whole(last.high_fils),
        "verdict": reading.verdict,
        "units_percent": None if reading.units_percent is None else estimate(reading.units_percent, 1),
        "noise_removed_percent": percent(reading.noise_removed_percent),
        "harm_line_fils": whole(reading.harm_line_fils),
    }


# ---------------------------------------------------------------- rules


def science_rules(rules: Rules) -> "ScienceRules":
    """Worker only: loads NumPy."""
    from science.types import Rules as ScienceRules

    return ScienceRules(**rules.model_dump())


def contract_rules(rules: "ScienceRules") -> Rules:
    return Rules(**{name: getattr(rules, name) for name in Rules.model_fields})
