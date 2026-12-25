"""What became of each item of a decision about many. One that cannot be done does not stop the others."""

from collections.abc import Sequence
from typing import Literal

from thaman.common.problems import Problem
from thaman.contract.common import Outcome, Outcomes, RuleCode

Trouble = Literal["not_found", "already_decided", "too_late", "against_a_rule", "not_yours"]

WORDS: dict[RuleCode, str] = {
    "least_margin": "The margin would fall below the least one.",
    "largest_step": "This is too far from today's price for one step.",
    "rest_days": "The last change of this price is too recent.",
    "known_value": "Everybody knows this product, and it would be too far above the other shops.",
    "permission": "This price may only rise with the permission of the Ministry.",
    "stock": "The stock is too small: a lower price would only empty the shelf earlier.",
    "price_level": "The whole shop would become dearer than its costs.",
    "labels_per_night": "There are as many changes in that night as the staff can do.",
}


def done(item: int) -> Outcome:
    return Outcome(id=item, done=True)


def refused(item: int, problem: Trouble, rule: RuleCode | None = None) -> Outcome:
    return Outcome(id=item, done=False, problem=problem, rule=rule)


def collect(results: Sequence[Outcome]) -> Outcomes:
    good = sum(one.done for one in results)
    return Outcomes(results=list(results), done=good, refused=len(results) - good)


def against_a_rule(rule: RuleCode, field: str) -> Problem:
    """For a request about a single price. The rule is the code of the error at the field."""
    error = {"field": field, "code": rule, "message": WORDS[rule]}
    return Problem(409, "against_a_rule", WORDS[rule], extra={"errors": [error]})


def wrong_field(field: str, code: str, message: str) -> Problem:
    error = {"field": field, "code": code, "message": message}
    return Problem(422, "invalid", message, extra={"errors": [error]})


def missing(what: str) -> Problem:
    return Problem(404, "not_found", f"There is no such {what} at this desk.")
