"""First step: which product of a group people take.

Whatever makes them want rice this week (Ramadan, pay day, the weather, a mood that nobody can explain) moves the whole
group, not one bag against the other. So the split of each group's sales in each store and week, given how much it sold
in all, tells how strongly prices move buyers between the products, and nobody has to explain why it sold so much. The
old price manager's habit to raise prices when people want to buy does no harm here: he does it for the whole group.

The split is a multinomial logit: each store has its own liking for each product, the pull of the price is the same in
the stores of a cluster. All groups and clusters are solved at the same time, by Newton's method."""

from dataclasses import dataclass

import numpy as np
from scipy import optimize

from science.catalogue.arrays import shelf
from science.learn.expect import SAME_PRODUCT, group_sum, of_group
from science.learn.weeks import Weeks, by_cluster, stores_of, surprise
from science.types import Bools, Floats, G, Ints, J, K, S

FIRST_PULL = 3.5
LOOSE = 1e-3  # keeps the likings of a store apart, which only count against each other
SAME = 1e-5  # a Newton step below this changes nothing any more
NEAR = 2e-3  # and one below this next to nothing in the likelihood, which is all that the habits need
FIT_ON = np.arange(0, G, 5)  # groups from every category that show how people remember prices


@dataclass(frozen=True, slots=True)
class Habits:
    """How people feel a price that is not the one they remember; the same for all products."""

    memory: float  # share of the way that the remembered price moves in a week
    loss: float  # a step above the remembered price counts so much more
    gain: float  # and one below it so much


@dataclass(frozen=True, slots=True, eq=False)
class Split:
    """What the first step found."""

    habits: Habits
    pull: Floats  # J x K
    error: Floats  # G x K x M x M: covariance of the pulls of a group, by its slots
    liking: Floats  # J x S: log weight at the normal price; only differences within a group mean something
    stickers: Floats  # J x K x W: reduced packs beside it make a product so many times as attractive


def felt(step: Floats, habits: Habits) -> Floats:
    """The log price as people feel it."""
    gap = surprise(step, habits.memory)
    return np.asarray(step + np.where(gap > 0, habits.loss, habits.gain) * gap)


def split(weeks: Weeks) -> Split:
    habits = _habits(weeks)
    price = felt(weeks.step, habits)
    everything = _Puzzle.of(weeks, np.arange(G), np.ones_like(weeks.step))
    first = everything.solve(price)
    # Now that it is known what the full packs would have sold, the reduced ones can be weighed against them.
    likes, pull = everything.by_product(first)
    full = by_cluster(_expected(weeks, likes, pull, price))
    reduced = np.zeros_like(weeks.step)
    reduced[shelf().fresh] = by_cluster(weeks.history.reduced_units.astype(np.float64))
    times = 1 + reduced / np.maximum(full, 0.5)
    second = _Puzzle.of(weeks, np.arange(G), times**-SAME_PRODUCT).solve(price, first)
    likes, pull = everything.by_product(second)
    return Split(
        habits, pull, second.error.reshape(G, K, *second.error.shape[1:]), likes, times ** (1 - SAME_PRODUCT)
    )


def _habits(weeks: Weeks) -> Habits:
    """The memory and the surprise under which the split of some groups is the most likely one."""
    some = _Puzzle.of(weeks, FIT_ON, np.ones_like(weeks.step))
    last: list[_Solved] = []

    def unlikely(guess: Floats) -> float:
        habits = Habits(float(np.clip(guess[0], 0.02, 0.95)), float(guess[1]), float(guess[2]))
        solved = some.solve(felt(weeks.step, habits), last[-1] if last else None, NEAR)
        last[:] = [solved]
        return -solved.likelihood

    corners = np.array([[0.30, 0.35, 0.20], [0.40, 0.35, 0.20], [0.30, 0.45, 0.20], [0.30, 0.35, 0.10]])
    found = optimize.minimize(
        unlikely,
        corners[0],
        method="Nelder-Mead",
        options={"initial_simplex": corners, "xatol": 0.01, "fatol": 1.0, "maxiter": 40},
    )
    return Habits(*(float(number) for number in found.x))


def _expected(weeks: Weeks, liking: Floats, pull: Floats, price: Floats) -> Floats:
    """J x S x W: what each product would have sold of the total of its group."""
    cluster = shelf().cluster_of
    weight = np.moveaxis(np.exp(liking[:, :, None] - (pull[:, :, None] * price)[:, cluster]), 2, 0)
    share = weight / of_group(group_sum(weight))
    part = _in_part(share, np.moveaxis(weeks.there, 2, 0))
    total = of_group(group_sum(np.moveaxis(weeks.sold, 2, 0)))
    return np.moveaxis(total * part / np.maximum(of_group(group_sum(part)), 1e-12), 0, 2)


def _in_part(share: Floats, there: Floats) -> Floats:
    """The weight of a product that was missing for a while.

    With the share p while it is there, which is the part a of the week, it sells the part a * p of everything, because
    its buyers take a neighbour as soon as it is gone. A logit in which its weight is just a times as big would say
    more than that, so the weight is made smaller until it says a * p."""
    return np.asarray(share * there * (1 - share) / np.maximum(1 - there * share, 1e-9))


@dataclass(frozen=True, slots=True, eq=False)
class _Solved:
    liking: Floats  # P x stores x M
    pull: Floats  # P x M
    error: Floats  # P x M x M
    likelihood: float


@dataclass(frozen=True, slots=True, eq=False)
class _Puzzle:
    """The split of some groups in all clusters, as one problem for each pair, P in all: P x stores x W x M."""

    groups: Ints
    slots: Ints  # groups x M
    used: Bools  # P x 1 x 1 x M
    sold: Floats
    there: Floats
    beside: Floats  # P x 1 x W x M: what stickers leave of the weight of a full pack

    @classmethod
    def of(cls, weeks: Weeks, groups: Ints, beside: Floats) -> "_Puzzle":
        goods = shelf()
        slots = goods.slots[groups]
        used = np.repeat(goods.slot_used[groups], K, axis=0)[:, None, None]
        there = cls._stores(weeks.there, slots)
        sold = np.where(used & (there > 0), cls._stores(weeks.sold, slots), 0.0)
        return cls(groups, slots, used, sold, there, cls._clusters(beside, slots))

    @staticmethod
    def _stores(values: Floats, slots: Ints) -> Floats:
        picked = values[slots[:, None, None, :], stores_of()[None, :, :, None]]
        return np.moveaxis(picked, -1, -2).reshape(-1, stores_of().shape[1], values.shape[2], slots.shape[1])

    @staticmethod
    def _clusters(values: Floats, slots: Ints) -> Floats:
        picked = values[slots[:, None, :], np.arange(K)[None, :, None]]
        return np.swapaxes(picked, -1, -2).reshape(-1, 1, values.shape[2], slots.shape[1])

    def by_product(self, solved: _Solved) -> tuple[Floats, Floats]:
        """The likings J x S and the pulls J x K, for the products of these groups."""
        liking, pull = np.zeros((J, S)), np.zeros((J, K))
        for place, group in enumerate(self.groups):
            products = shelf().members[group]
            for cluster in range(K):
                problem = place * K + cluster
                pull[products, cluster] = solved.pull[problem, : products.size]
                liking[products[:, None], stores_of()[cluster]] = solved.liking[problem, :, : products.size].T
        return liking, pull

    def _chances(self, liking: Floats, pull: Floats, price: Floats) -> Floats:
        worth = np.where(self.used, liking[:, :, None, :] - pull[:, None, None, :] * price, -np.inf)
        share = np.exp(worth - worth.max(axis=-1, keepdims=True)) * self.beside
        share /= share.sum(axis=-1, keepdims=True)
        weight = _in_part(share, self.there)
        return np.asarray(weight / np.maximum(weight.sum(axis=-1, keepdims=True), 1e-300))

    def solve(self, felt_price: Floats, start: _Solved | None = None, enough: float = SAME) -> _Solved:
        size, stores, _, most = self.sold.shape
        price = self._clusters(felt_price, self.slots)
        total = self.sold.sum(axis=-1, keepdims=True)
        if start is None:
            liking = np.log((self.sold.sum(axis=2) + 0.5) / (total.sum(axis=2) + 1))
            pull = np.full((size, most), FIRST_PULL)
        else:
            liking, pull = start.liking, start.pull
        eye = np.eye(most)
        for _ in range(25):
            chance = self._chances(liking, pull, price)
            expected = total * chance
            miss = self.sold - expected
            root = np.sqrt(total) * chance
            dear = root * price
            turned = np.swapaxes(root, -1, -2)
            # The likings of each store only touch the pulls, never those of another store: so they are worked out
            # store by store, and one small system for the pulls is left.
            inner = eye * (expected.sum(axis=2)[..., None] + LOOSE) - turned @ root
            cross = turned @ dear - eye * (expected * price).sum(axis=2)[..., None]
            outer = eye * ((expected * price**2).sum(axis=(1, 2))[..., None] + LOOSE)
            outer = outer - (np.swapaxes(dear, -1, -2) @ dear).sum(axis=1)
            slope_liking = miss.sum(axis=2) - LOOSE * liking
            slope_pull = -(miss * price).sum(axis=(1, 2)) - LOOSE * (pull - FIRST_PULL)
            towards = np.linalg.solve(inner, np.concatenate([cross, slope_liking[..., None]], axis=-1))
            across = np.swapaxes(cross, -1, -2)
            rest = outer - (across @ towards[..., :-1]).sum(axis=1)
            wanted = slope_pull - (across @ towards[..., -1:])[..., 0].sum(axis=1)
            step = np.linalg.solve(rest, wanted[..., None])[..., 0]
            pull = pull + step
            liking = liking + towards[..., -1] - (towards[..., :-1] @ step[:, None, :, None])[..., 0]
            if np.abs(step).max() < enough:
                break
        chance = self._chances(liking, pull, price)
        expected = total * chance
        seen = expected > 0.5
        misses = np.where(seen, (self.sold - expected) ** 2 / np.where(seen, expected, 1), 0).sum(
            axis=(1, 2, 3)
        )
        free = seen.sum(axis=(1, 2, 3)) - (total[..., 0] > 0).sum(axis=(1, 2)) - most * (stores + 1)
        more_than_luck = np.maximum(misses / np.maximum(free, 1), 1.0)
        logs = np.log(np.where(self.sold > 0, np.maximum(chance, 1e-300), 1.0))
        return _Solved(
            liking, pull, np.linalg.inv(rest) * more_than_luck[:, None, None], float((self.sold * logs).sum())
        )
