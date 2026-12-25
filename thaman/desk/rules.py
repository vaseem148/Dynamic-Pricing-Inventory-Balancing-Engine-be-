"""The rules of a desk: read by everybody, changed by whoever may. The proposals of the next night keep the new ones;
the ones that are open already are checked against them when somebody says yes."""

from thaman.contract.rules import RuleChanged, Rules, RulesPage
from thaman.desk import log
from thaman.desks.usual import USUAL_RULES
from thaman.desks.visits import Visit, open_day
from thaman.stream.tell import tell_changed


def page(visit: Visit) -> RulesPage:
    return _page(visit, Rules(**visit.desk.rules))


def _page(visit: Visit, rules: Rules) -> RulesPage:
    return RulesPage(rules=rules, usual=USUAL_RULES, may_edit=visit.may("edit_rules"))


def differences(old: Rules, new: Rules) -> list[RuleChanged]:
    return [
        RuleChanged.model_validate({"rule": name, "old": getattr(old, name), "new": getattr(new, name)})
        for name in Rules.model_fields
        if getattr(old, name) != getattr(new, name)
    ]


def change(visit: Visit, new: Rules) -> RulesPage:
    visit.need("edit_rules")
    with open_day(visit) as desk:
        changed = differences(Rules(**desk.rules), new)
        if changed:
            desk.rules = new.model_dump(mode="json")
            desk.save(update_fields=["rules"])
            lines = [one.model_dump(mode="json") for one in changed]
            log.write(desk, visit, "rules_changed", count=len(changed), rules=lines)
            tell_changed(desk.pk, "rules", "proposals")
    return _page(visit, new)
