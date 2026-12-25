"""The rules a new desk starts with: the same as science.types.Rules (a test says so), without loading NumPy."""

from thaman.contract.rules import Rules

USUAL_RULES = Rules(
    least_margin_percent=8,
    largest_step_percent=10,
    rest_days=14,
    known_value_percent=5,
    price_level_percent=0,
    labels_per_night=30,
    sure_percent=80,
    allow_rises_with_permission=False,
    largest_markdown_percent=60,
)
