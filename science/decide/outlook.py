"""What the coming days will sell, and what a sale costs that does not happen: for the markdowns and the lorries."""

from dataclasses import dataclass

import numpy as np

from science.catalogue.arrays import shelf
from science.learn.expect import buyers, group_sum, of_group, remembered, rivals
from science.money import VAT_BP
from science.types import Books, Floats, Ints, Learned

# What a newer pack that is left over because of an old one is still worth, as a part of its cost: one pack less is
# ordered, but some of those that stay are thrown away in the end.
KEEPS = 0.8
# What it costs to throw a pack away, beside its price, as a part of its cost: about a quarter for the work and the fee,
# and the rest is what the chain is ready to pay so that less food is thrown away. It is the smallest number with which
# clearly less ends in the bin than with the old rule in each of the first three markets (a tenth to a fifth less in
# eight weeks); against a quarter it costs 0.3 percent of the profit of the fresh goods.
THROWING_AWAY = 0.4


@dataclass(frozen=True, slots=True, eq=False)
class Outlook:
    """The coming days at the prices of the first one and with everything on the shelf. J x S where nothing else is
    said, money in fils."""

    per_day: Floats  # J x S x D: packs
    share: Floats  # the product's part of what its group sells
    net: Floats  # what the till keeps of the price
    margin: Floats  # what is lost with a pack of the group that is not sold
    reach: Floats  # J: how much of a gain comes from outside the group
    spread: Floats  # J: variance of a day's sales over their mean
    level_sd: Floats  # how far the usual sales may be off, as a factor


def net(price_fils: Ints | Floats) -> Floats:
    """A shelf price without VAT."""
    return np.asarray(price_fils * (10_000 / (10_000 + VAT_BP)))


def outlook(learned: Learned, books: Books, price_fils: Ints, cost_fils: Ints, days: int) -> Outlook:
    """From the first day that is not in the books on. `price_fils` is J x S, `cost_fils` J."""
    goods = shelf()
    people = buyers(
        learned,
        np.arange(books.next_day, books.next_day + days),
        remembered(learned, books),
        rivals(learned, books.rival_fils[:, :, books.days - 1].astype(np.int64)),
    )
    packs = people.by_day(price_fils)
    usual = packs[:, :, :7].mean(axis=2)
    share, brings = usual / of_group(group_sum(usual)), net(price_fils)
    still_worth = np.where(goods.fresh_row >= 0, KEEPS, 1.0) * cost_fils
    return Outlook(
        per_day=packs,
        share=share,
        net=brings,
        margin=of_group(group_sum(share * (brings - still_worth[:, None]))),
        reach=learned.reach[goods.group_of],
        spread=np.maximum(learned.spread, 1.0),
        level_sd=learned.level_sd,
    )
