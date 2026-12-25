"""Everything a person decides: prices, markdowns, lorries, experiments, runs of the laboratory and the rules, and the
log of who did what.

`shapes` turns what the science says into what the pages show. `rulebook` checks a price against the rules of the desk.
One module for each page has its queries and its decisions, and `night` is what becomes of the decisions when a day
ends. Only `night`, `answers` and `laboratory` load the science: they run in the worker, where `jobs` starts them.
"""
