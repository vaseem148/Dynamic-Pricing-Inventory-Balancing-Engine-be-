"""The rules of a desk, checked for one price at the moment somebody decides about it.

The night has kept them when it worked out its proposals. Between then and now somebody may have changed the rules, put
another price in place of the computed one, or approved so many changes that the staff cannot do one more. So every
price is looked at again before it is accepted. Two rules belong to the night alone: `price_level` weighs all prices of
the shop against each other, and `stock` needs the forecast.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import get_args

from science.money import VAT_BP
from thaman.contract.common import RuleCode
from thaman.contract.rules import Rules
from thaman.desk.shapes import Fields, change_percent, percent

NIGHT_ONLY: tuple[RuleCode, ...] = ("stock", "price_level")
IN_ORDER: tuple[RuleCode, ...] = get_args(RuleCode)
ALMOST = 1e-9  # a price that is exactly at a limit is allowed, whatever the last digits of a fraction are


@dataclass(frozen=True, slots=True)
class Standing:
    """What the rules have to know about the price of one product in one cluster, as things are today."""

    now_fils: int
    cost_fils: int
    rivals_fils: tuple[int, ...]  # of the shops that sell it too
    known_value: bool
    needs_permission: bool
    rested_days: int | None  # on the first morning of the new price; None: it never changed as far as we know
    labels_that_night: int  # changes in each store of the cluster that are decided already


@dataclass(frozen=True, slots=True)
class Check:
    code: RuleCode
    limit: float
    value: float
    kept: bool

    def fields(self, decided: bool = False) -> Fields:
        return {
            "code": self.code,
            "limit": self.limit,
            "value": self.value,
            "kept": self.kept,
            "decided": decided,
        }


def _margin(price_fils: int, cost_fils: int) -> float:
    """Percent of the price without VAT, not rounded, in the same words as science/decide/review.py."""
    return 100 * (1 - cost_fils * (1 + VAT_BP / 10_000) / price_fils)


def _above(price_fils: int, rivals_fils: Sequence[int]) -> float:
    """How far a price is above the mean of the other shops; below it, the number is negative."""
    return 100 * (price_fils / (sum(rivals_fils) / len(rivals_fils)) - 1)


def checks(rules: Rules, standing: Standing, new_fils: int) -> list[Check]:
    """Every rule that can be checked for this price, with its limit and what the price has. A limit counts to the fils,
    as in the night; only what is shown is rounded.

    A price that breaks a rule today may always move towards keeping it: a margin that is too thin may grow in steps, a
    product that is too dear beside the others may get cheaper, though it is still outside after this step.
    """
    now, least = standing.now_fils, rules.least_margin_percent
    rises, falls = new_fils > now, new_fils < now
    step = change_percent(now, new_fils)
    margin = _margin(new_fils, standing.cost_fils)
    found = [
        Check(
            "least_margin",
            least,
            percent(margin),
            margin >= least - ALMOST or (rises and _margin(now, standing.cost_fils) < least - ALMOST),
        ),
        Check(
            "largest_step",
            rules.largest_step_percent,
            abs(step),
            100 * abs(new_fils - now) <= (rules.largest_step_percent + ALMOST) * now,
        ),
    ]
    if standing.rested_days is not None:
        found.append(
            Check(
                "rest_days",
                rules.rest_days,
                standing.rested_days,
                standing.rested_days >= rules.rest_days,
            )
        )
    if standing.known_value and standing.rivals_fils:
        above, most = _above(new_fils, standing.rivals_fils), rules.known_value_percent
        found.append(Check("known_value", most, percent(above), above <= most + ALMOST or falls))
    if standing.needs_permission:
        # The limit is the rise that is possible without a permission, which is none.
        found.append(Check("permission", 0, max(step, 0.0), not rises or rules.allow_rises_with_permission))
    labels = standing.labels_that_night + 1
    found.append(Check("labels_per_night", rules.labels_per_night, labels, labels <= rules.labels_per_night))
    return found


def broken(rules: Rules, standing: Standing, new_fils: int) -> RuleCode | None:
    """The first rule that forbids this price, in the order in which the pages list them."""
    return next((check.code for check in checks(rules, standing, new_fils) if not check.kept), None)


def checks_of_a_person(
    rules: Rules, standing: Standing, new_fils: int, of_the_night: list[Fields]
) -> list[Fields]:
    """The list of rules beside a price that a person suggested. What only the night can know stays as it said."""
    by_code = {check.code: check.fields() for check in checks(rules, standing, new_fils)}
    for old in of_the_night:
        if old["code"] in NIGHT_ONLY:
            by_code[old["code"]] = {**old, "decided": False}
    return [by_code[code] for code in IN_ORDER if code in by_code]


def may_stand_on_a_label(price_fils: int) -> bool:
    """The ladder of science/ladder.py without NumPy (a test compares them): 3.50, 4.75, 12.95, 19.99, 25.00, and below
    three dirhams every five fils."""
    if price_fils < 300:
        return price_fils >= 50 and price_fils % 5 == 0
    endings = {0, 25, 50, 75, 95, 99} if price_fils < 1000 else {0, 50, 75, 95, 99}
    return price_fils < 200_00 and price_fils % 100 in endings
