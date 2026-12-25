"""New prices go to the electronic labels in the night. The labels are simulated and behave like real ones: 97 of 100
answer at once, two at the second or third try in the morning, and one stays silent until somebody goes there."""

from datetime import date
from hashlib import blake2b

import numpy as np

from science.catalogue.arrays import shelf
from science.types import Ints
from thaman.desks.models import Desk, Label, PriceChange

AT_ONCE, LATE = 0.97, 0.02


def tries_of(day: date, product_id: int, store_id: int) -> int | None:
    """1, 2 or 3; None: it does not answer at all. Drawn from the day and the place, so a night that is worked out
    twice finds the same silent labels."""
    seed = blake2b(f"{day.isoformat()} {product_id} {store_id}".encode(), digest_size=8).digest()
    roll = int.from_bytes(seed, "big") / 2**64
    if roll < AT_ONCE:
        return 1
    if roll < AT_ONCE + LATE * 0.7:
        return 2
    return 3 if roll < AT_ONCE + LATE else None


def tidy_up(desk: Desk) -> None:
    """The day is over: what answered late or was mended is right now, and the tills take the new price from
    tomorrow on."""
    Label.objects.filter(desk=desk).exclude(answers_on_try=None, mended=False).delete()


def send(desk: Desk, morning: date, old: Ints, new: Ints) -> None:
    """J x S: what the labels should have shown, and what they should show from tomorrow morning on. Afterwards the
    table has the labels that are not right."""
    silent = {(one.product_id, one.store_id): one for one in Label.objects.filter(desk=desk)}
    changes = {
        (one.product_id, one.cluster_id): one
        for one in PriceChange.objects.filter(desk=desk, starts=morning, state="on_shelf")
    }
    clusters = shelf().cluster_of
    asked = np.argwhere(old != new).tolist()
    wrong, answered = [], 0
    for product, store in asked:
        product_id, store_id = product + 1, store + 1
        before, price = int(old[product, store]), int(new[product, store])
        change = changes.get((product_id, int(clusters[store]) + 1))
        dead = silent.get((product_id, store_id))
        if dead is not None:
            _nobody_hears(dead, change, price)
            continue
        tries = tries_of(morning, product_id, store_id)
        if tries == 1:
            answered += 1
            continue
        wrong.append(
            Label(
                desk=desk,
                store_id=store_id,
                product_id=product_id,
                change=change,
                shows_fils=before,
                should_fils=price,
                till_fils=min(before, price),
                since=morning,
                answers_on_try=tries,
            )
        )
    Label.objects.bulk_create(wrong)
    desk.labels_changed, desk.labels_at_once = len(asked), answered


def _nobody_hears(dead: Label, change: PriceChange | None, price: int) -> None:
    """This label still shows the price from before it fell silent, and nobody can tell it a new one."""
    if dead.shows_fils == price:
        dead.delete()  # right again, by going back
        return
    dead.should_fils, dead.change = price, change
    dead.till_fils = min(price, dead.shows_fils)
    dead.save()
