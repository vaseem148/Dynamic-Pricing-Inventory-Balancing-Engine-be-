"""Learning from the neighbours.

The sales of one product in one cluster say only roughly how its buyers react to its price. But the products of a group
are alike, so are the groups of a category, and so is the same product in another quarter. How much alike is itself
learned (by restricted maximum likelihood): each number then moves towards those of its neighbours, the further the
less its own sales had to say. A product whose price never changed gets the number of its group, with a wide range.

All of this happens on logarithms, because a pull is never negative and strong ones differ by more than weak ones."""

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize

from science.catalogue.arrays import shelf
from science.types import C, Floats, Ints, J, K

# The formula is simpler than people are: it lets all households of a quarter react alike. What that costs was measured
# in the markets 7, 8 and 9 and is counted as noise here: for a product everywhere, and for it in one cluster.
FORM_PRODUCT, FORM_CLUSTER = 0.035, 0.02
WIDE = 0.35  # log error of a pull about which its own sales say nothing at all


@dataclass(frozen=True, slots=True, eq=False)
class Pooled:
    pull: Floats  # J x K
    sd: Floats  # J x K
    apart: Floats  # how far groups, products, and products in one cluster are apart, as log deviations
    shared: float  # part of the uncertainty that the clusters of a product share


def pool(pull: Floats, error: Floats) -> Pooled:
    """`pull` is J x K, `error` the covariance of the pulls of each group, G x K x M x M."""
    parts = [_category(category, pull, error) for category in range(C)]

    def misfit(sizes: Floats) -> float:
        return float(sum(part.misfit(sizes) for part in parts))

    found = optimize.minimize(
        misfit,
        [math.log(size) for size in (0.12, 0.12, 0.03)],
        method="Nelder-Mead",
        options={"xatol": 0.03, "fatol": 0.05, "maxiter": 120},
    )
    mean, sd, shared = np.empty((J, K)), np.empty((J, K)), []
    for part in parts:
        guess, covariance = part.best(found.x)
        mean[part.products] = np.exp(guess).reshape(-1, K)
        sd[part.products] = np.sqrt(np.diag(covariance)).reshape(-1, K)
        blocks = covariance.reshape(part.products.size, K, part.products.size, K)
        own = blocks[np.arange(part.products.size), :, np.arange(part.products.size), :]
        shared.append(
            (own.sum(axis=(1, 2)) - np.trace(own, axis1=1, axis2=2))
            / (K - 1)
            / np.trace(own, axis1=1, axis2=2)
        )
    return Pooled(mean, mean * sd, np.exp(found.x), float(np.concatenate(shared).mean()))


@dataclass(frozen=True, slots=True, eq=False)
class _Category:
    """The pulls of a category as one long row: product by product, and the clusters of each."""

    products: Ints
    seen: Floats  # logs of the pulls that were found
    noise: Floats  # their covariance
    clusters: Floats  # one column for each cluster
    same: tuple[Floats, Floats, Floats]  # 1 where two numbers belong to the same group, product, and both

    def spread(self, sizes: Floats) -> Floats:
        group, product, cell = np.exp(2 * np.clip(sizes, -7, 1))
        return np.asarray(group * self.same[0] + product * self.same[1] + cell * self.same[2])

    def misfit(self, sizes: Floats) -> float:
        """Minus twice the restricted log likelihood."""
        root = np.linalg.cholesky(self.noise + self.spread(sizes))
        both = np.linalg.solve(root, np.column_stack([self.clusters, self.seen]))
        design, seen = both[:, :-1], both[:, -1]
        inner = design.T @ design
        rest = seen - design @ np.linalg.solve(inner, design.T @ seen)
        return float(2 * np.log(np.diag(root)).sum() + np.linalg.slogdet(inner)[1] + rest @ rest)

    def best(self, sizes: Floats) -> tuple[Floats, Floats]:
        """The best guess of each number and the covariance of what is still wrong with it."""
        apart = self.spread(sizes)
        whole = np.linalg.inv(self.noise + apart)
        middle = np.linalg.inv(self.clusters.T @ whole @ self.clusters)
        centre = middle @ (self.clusters.T @ (whole @ self.seen))
        own = apart @ whole
        guess = self.clusters @ centre + own @ (self.seen - self.clusters @ centre)
        left = self.clusters - own @ self.clusters
        return guess, apart - own @ apart + left @ middle @ left.T


def _category(category: int, pull: Floats, error: Floats) -> _Category:
    goods = shelf()
    products = np.flatnonzero(goods.category_of == category)
    size, first = products.size, int(products[0])
    row = np.arange(size * K).reshape(size, K)
    noise = np.zeros((size * K, size * K))
    for group in np.flatnonzero(goods.category_of_group == category):
        members = goods.members[group]
        for cluster in range(K):
            mine = np.maximum(pull[members, cluster], 0.5)
            block = error[group, cluster][: members.size, : members.size] / np.outer(mine, mine)
            # An error on the scale of the number itself has no logarithm to speak of: such a pull says nothing.
            weak = np.maximum(np.sqrt(np.diag(block)) / WIDE, 1.0)
            at = row[members - first, cluster]
            noise[np.ix_(at, at)] = block * np.outer(weak, weak)
    product = np.repeat(np.arange(size), K)
    group_of = goods.group_of[products][product]
    same_product = (product[:, None] == product).astype(np.float64)
    noise += FORM_PRODUCT**2 * same_product + FORM_CLUSTER**2 * np.eye(size * K)
    seen = np.log(np.clip(pull[products], 0.5, 12)).ravel()
    return _Category(
        products=products,
        seen=seen,
        noise=noise,
        clusters=np.tile(np.eye(K), (size, 1)),
        same=((group_of[:, None] == group_of).astype(np.float64), same_product, np.eye(size * K)),
    )
