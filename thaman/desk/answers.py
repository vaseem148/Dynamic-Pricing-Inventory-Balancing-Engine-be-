"""The worker's side of thaman/desk/ask.py. Loads the science."""

import json
from datetime import timedelta

from django.core.serializers.json import DjangoJSONEncoder

from science.catalogue.arrays import shelf
from science.decide.experiments import NoExperiment
from science.types import K
from thaman.common.market_day import ONE_DAY, day_of
from thaman.desk import shapes
from thaman.desks.models import Desk, Question


def answer(question_id: int) -> None:
    question = Question.objects.select_related("desk").filter(pk=question_id).first()
    if question is None or question.answer is not None or question.day != question.desk.day:
        return  # the desk has gone, somebody else was quicker, or the day is over
    try:
        found = _plan(question.desk, **question.asked)
    except NoExperiment as no:
        question.trouble = str(no)[:300]
    else:
        question.answer = json.loads(json.dumps(found, cls=DjangoJSONEncoder))
    question.save(update_fields=["answer", "trouble"])
    # Yesterday's questions are of no use to anybody.
    Question.objects.filter(desk=question.desk, day__lt=question.day - timedelta(days=1)).delete()


def _plan(desk: Desk, *, product_id: int, b_fils: int, days: int) -> shapes.Fields:
    from thaman.night.memory import live_of

    live, tomorrow = live_of(desk), desk.day + ONE_DAY
    setup = live.set_up_experiment(product_id - 1, b_fils, day_of(tomorrow), days)
    since = live.books.price_since[product_id - 1]
    clusters = shelf().cluster_of
    return {
        **shapes.experiment(setup),
        # The newest price of any store in the area counts: an experiment is one more change for its customers.
        "rested_days": [day_of(tomorrow) - int(since[clusters == cluster].max()) for cluster in range(K)],
    }
