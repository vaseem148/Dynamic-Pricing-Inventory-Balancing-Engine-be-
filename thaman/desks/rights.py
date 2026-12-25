"""Who may do what: one table, asked in one place (`Visit.need`), tested operation by operation with every role."""

from typing import get_args

from thaman.contract.desk import Permission, Role

EVERYTHING: tuple[Permission, ...] = get_args(Permission)

RIGHTS: dict[Role, tuple[Permission, ...]] = {
    # Prepares prices and tries them out, but does not decide.
    "analyst": ("suggest_prices", "run_experiments", "run_lab"),
    "manager": EVERYTHING,
    # Only in the own store: see Visit.need_store.
    "store": ("decide_markdowns", "decide_lorries", "mend_labels"),
    "viewer": (),
}
