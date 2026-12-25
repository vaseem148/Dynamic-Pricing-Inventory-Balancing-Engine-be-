"""The tables.

Every row of a desk goes with its desk, and the database does that, not Python. Days are days of the market
(`thaman.common.market_day`), instants are of our time. Stores, clusters, categories and products are rows of the
catalogue in `science/catalogue`, which is part of the code: their ids are plain numbers here. Money is a whole number
of fils. What only one page shows is one JSON value in the shape of the contract.
"""

from uuid import uuid4

from django.contrib.postgres.fields import ArrayField
from django.db import models
from django.db.models import Q

from thaman.common.clock import now


def ints() -> "ArrayField[list[int], list[int]]":
    return ArrayField(models.IntegerField(), default=list)


def floats() -> "ArrayField[list[float], list[float]]":
    return ArrayField(models.FloatField(), default=list)


class Desk(models.Model):
    """One visitor's shop: where its market stands, its clock and its rules."""

    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    template = models.BooleanField(default=False)  # the first evening, of which every new desk is a copy
    market = models.SmallIntegerField(default=1)
    day = models.DateField()  # today: the shop is open, and its sales are counted when the day ends
    playing = models.BooleanField(default=True)
    day_started_at = models.DateTimeField(null=True)  # the clock runs since then; null: it stands
    seconds_before = models.FloatField(default=0)  # of today, before day_started_at
    closing = models.BooleanField(default=False)  # the night is being worked out: nothing can be decided
    rules = models.JSONField()
    labels_changed = models.IntegerField(default=0)  # in the last night
    labels_at_once = models.IntegerField(default=0)  # and how many of them answered at the first try
    seen_at = models.DateTimeField(default=now)  # when somebody looked at it last
    created_at = models.DateTimeField(default=now)

    class Meta:
        db_table = "desk"
        constraints = [
            models.UniqueConstraint(fields=["template"], condition=Q(template=True), name="one_template"),
            models.CheckConstraint(condition=Q(seconds_before__gte=0), name="desk_seconds"),
            models.CheckConstraint(condition=Q(closing=False) | Q(day_started_at=None), name="desk_night"),
        ]
        indexes = [
            models.Index(fields=["seen_at"], name="desk_seen"),
            models.Index(
                fields=["day_started_at"], condition=Q(day_started_at__isnull=False), name="desk_running"
            ),
        ]


class Session(models.Model):
    """A browser that is signed in. Of its token only the SHA-256 is kept."""

    token_hash = models.CharField(primary_key=True, max_length=64)
    desk = models.ForeignKey(Desk, on_delete=models.DB_CASCADE, related_name="sessions")
    role = models.CharField(max_length=10)
    store_id = models.SmallIntegerField(null=True)
    created_at = models.DateTimeField(default=now)
    expires_at = models.DateTimeField()

    class Meta:
        db_table = "session"
        constraints = [
            models.CheckConstraint(
                condition=Q(role__in=["analyst", "manager", "store", "viewer"]), name="session_role"
            ),
            # A store manager has a store, nobody else has one.
            models.CheckConstraint(
                condition=(Q(role="store") & Q(store_id__isnull=False))
                | (~Q(role="store") & Q(store_id__isnull=True)),
                name="session_store",
            ),
        ]


class Ticket(models.Model):
    """Opens the live stream once, within a short time."""

    token_hash = models.CharField(primary_key=True, max_length=64)
    desk = models.ForeignKey(Desk, on_delete=models.DB_CASCADE)
    expires_at = models.DateTimeField()

    class Meta:
        db_table = "ticket"


class Used(models.Model):
    """How often something limited was done in a stretch of time, see thaman/common/limits.py."""

    pk = models.CompositePrimaryKey("key", "began")
    key = models.CharField(max_length=80)
    began = models.DateTimeField()
    times = models.IntegerField()

    class Meta:
        db_table = "used"


class FirstStart(models.Model):
    """Whether the shared tables and the first evening are there, and to which files in science/data they belong."""

    id = models.SmallIntegerField(primary_key=True, default=1)
    belongs_to = models.CharField(max_length=80)
    percent = models.SmallIntegerField(default=0)
    done_at = models.DateTimeField(null=True)

    class Meta:
        db_table = "first_start"
        constraints = [models.CheckConstraint(condition=Q(id=1), name="first_start_once")]


# ---------------------------------------------------------------- the days


class ShopDay(models.Model):
    """What was decided for a day that is over: enough to run it again and get the same sales."""

    desk = models.ForeignKey(Desk, on_delete=models.DB_CASCADE)
    day = models.DateField()
    prices = models.BinaryField()  # J x S, see thaman/night/pack.py
    markdowns = models.BinaryField()  # F x S x A
    moves = models.JSONField(default=list)  # [product, from store, to store, packs], as indices

    class Meta:
        db_table = "shop_day"
        constraints = [models.UniqueConstraint(fields=["desk", "day"], name="shop_day_once")]


class SalesDay(models.Model):
    """What came of a day. By store (20 numbers each) for the first page, by product (300) for the product pages. The
    days before a desk began belong to the template, and only the last ones of them have numbers by product."""

    desk = models.ForeignKey(Desk, on_delete=models.DB_CASCADE)
    day = models.DateField()
    sales_fils = ints()
    profit_fils = ints()
    units = ints()
    visits = ints()
    wasted_fils = ints()
    empty_percent = floats()
    product_units = ints()
    product_fils = ints()  # what they cost on the shelf, reduced packs at the full price
    product_cost_fils = ints()  # of one pack on that day

    class Meta:
        db_table = "sales_day"
        constraints = [models.UniqueConstraint(fields=["desk", "day"], name="sales_day_once")]


class ProductWeek(models.Model):
    """Two years of a product, one number for each week. The same for everybody, filled at the first start."""

    product_id = models.SmallIntegerField(primary_key=True)
    first_day = models.DateField()  # of the first week; the weeks of a category begin on its review day
    units = ints()
    price_fils = ints()
    cost_fils = ints()
    offer = ArrayField(models.BooleanField(), default=list)

    class Meta:
        db_table = "product_week"


class ProductNow(models.Model):
    """What the lists and pages show about a product this morning. Written anew every night."""

    pk = models.CompositePrimaryKey("desk_id", "product_id")
    desk = models.ForeignKey(Desk, on_delete=models.DB_CASCADE)
    product_id = models.SmallIntegerField()
    prices_fils = ints()  # by cluster
    store_prices_fils = ints()  # what the labels should show; other than the cluster's only in an experiment
    cost_fils = models.IntegerField()
    margin_percent = models.FloatField()
    units_last_week = models.IntegerField()
    change_percent = models.FloatField()
    reaction = floats()  # value, low, high
    stock_days = models.FloatField()
    weeks = ints()  # packs of the last 12 weeks, oldest first
    stock = ints()  # by store
    stock_days_by_store = floats()
    stock_states = models.CharField(max_length=20)  # a letter for each store, see STOCK_STATES
    rivals_fils = ints()  # by rival, 0 for what is not compared
    details = models.JSONField()  # clusters, neighbours, leave_percent

    class Meta:
        db_table = "product_now"


STOCK_STATES = {"0": "sold_out", "s": "short", "f": "fine", "t": "too_much"}


# ---------------------------------------------------------------- prices


class Proposal(models.Model):
    desk = models.ForeignKey(Desk, on_delete=models.DB_CASCADE)
    product_id = models.SmallIntegerField()
    category_id = models.SmallIntegerField()
    cluster_id = models.SmallIntegerField()
    made_on = models.DateField()  # the day on which it can be decided
    starts = models.DateField()  # the morning on which it would be on the shelf
    now_fils = models.IntegerField()
    new_fils = models.IntegerField()
    computed_fils = models.IntegerField(
        null=True
    )  # what the science wanted, once a person put another price there
    cost_fils = models.IntegerField()  # as of the night in which it was made
    gain_fils = models.IntegerField()
    gain_low_fils = models.IntegerField()
    gain_high_fils = models.IntegerField()
    sure_percent = models.FloatField()
    driver = models.JSONField()
    decided_by_rule = models.CharField(max_length=20, null=True)  # null: no rule did
    state = models.CharField(max_length=10, default="open")
    suggested_by = models.CharField(max_length=60, null=True)
    decided_by = models.CharField(max_length=60, null=True)
    decided_on = models.DateField(null=True)
    reason = models.CharField(max_length=20, null=True)
    note = models.CharField(max_length=280, null=True)
    details = models.JSONField()  # the rest of ProposalPage

    class Meta:
        db_table = "proposal"
        constraints = [
            models.UniqueConstraint(
                fields=["desk", "product_id", "cluster_id", "starts"], name="proposal_once"
            ),
            models.CheckConstraint(
                condition=Q(state__in=["open", "approved", "rejected", "expired"]), name="proposal_state"
            ),
            models.CheckConstraint(condition=Q(now_fils__gt=0, new_fils__gt=0), name="proposal_prices"),
        ]
        indexes = [models.Index(fields=["desk", "state", "-gain_fils"], name="proposal_list")]


class Experiment(models.Model):
    desk = models.ForeignKey(Desk, on_delete=models.DB_CASCADE)
    product_id = models.SmallIntegerField()
    a_fils = models.IntegerField()  # today's price when it was planned, of most stores that keep it
    a_by_cluster = ints()
    b_fils = models.IntegerField()
    pairs = models.JSONField()  # [store with A, store with B], as ids
    starts = models.DateField()
    days = models.SmallIntegerField()
    state = models.CharField(max_length=10, default="planned")
    stopped_by = models.CharField(max_length=10, null=True)
    ended_on = models.DateField(null=True)
    adopted = models.BooleanField(null=True)
    verdict = models.CharField(max_length=15, default="too_early")
    days_seen = models.SmallIntegerField(default=0)
    effect_fils = models.IntegerField(null=True)  # more profit with B per store and week
    effect_low_fils = models.IntegerField(null=True)
    effect_high_fils = models.IntegerField(null=True)
    units_percent = models.JSONField(null=True)
    promised_fils = models.IntegerField()
    promised_low_fils = models.IntegerField()
    promised_high_fils = models.IntegerField()
    noise_removed_percent = models.FloatField(default=0)
    harm_line_fils = models.IntegerField(default=0)
    visible_after_days = models.SmallIntegerField(null=True)
    smallest_visible_fils = models.IntegerField(default=0)
    started_by = models.CharField(max_length=60)

    class Meta:
        db_table = "experiment"
        constraints = [
            models.UniqueConstraint(
                fields=["desk", "product_id"],
                condition=Q(state__in=["planned", "running"]),
                name="experiment_one_at_a_time",
            ),
            models.CheckConstraint(
                condition=Q(state__in=["planned", "running", "finished", "stopped"]), name="experiment_state"
            ),
            models.CheckConstraint(
                condition=Q(verdict__in=["too_early", "b_better", "a_better", "no_difference"]),
                name="experiment_verdict",
            ),
            models.CheckConstraint(condition=Q(b_fils__gt=0), name="experiment_price"),
        ]


class ExperimentDay(models.Model):
    experiment = models.ForeignKey(Experiment, on_delete=models.DB_CASCADE, related_name="points")
    day = models.SmallIntegerField()  # 1 after the first day with sales
    effect_fils = models.IntegerField()
    low_fils = models.IntegerField()
    high_fils = models.IntegerField()
    single_low_fils = models.IntegerField()
    single_high_fils = models.IntegerField()

    class Meta:
        db_table = "experiment_day"
        constraints = [models.UniqueConstraint(fields=["experiment", "day"], name="experiment_day_once")]


class PriceChange(models.Model):
    """A decided price: planned until the night before `starts`, then on the shelf."""

    desk = models.ForeignKey(Desk, on_delete=models.DB_CASCADE)
    product_id = models.SmallIntegerField()
    cluster_id = models.SmallIntegerField()
    old_fils = models.IntegerField()
    new_fils = models.IntegerField()
    starts = models.DateField()
    decided_on = models.DateField()
    state = models.CharField(max_length=10, default="planned")
    source = models.CharField(max_length=10, default="proposal")
    proposal = models.ForeignKey(Proposal, null=True, on_delete=models.DB_SET_NULL)
    experiment = models.ForeignKey(Experiment, null=True, on_delete=models.DB_SET_NULL)
    # the change that this one undoes
    takes_back = models.ForeignKey("self", null=True, on_delete=models.DB_SET_NULL)
    by = models.CharField(max_length=60)
    reason = models.CharField(max_length=20, null=True)
    note = models.CharField(max_length=280, null=True)
    labels = models.SmallIntegerField(default=0)  # that had to change; the ones that did not are in `label`
    # a week: what it leaves to other prices of its category and brings in visits, as in the gain of its proposal
    room_fils = models.IntegerField(default=0)
    gain_so_far = models.JSONField(null=True)  # value, low, high

    class Meta:
        db_table = "price_change"
        constraints = [
            # Two decisions for one label in one morning cannot be.
            models.UniqueConstraint(
                fields=["desk", "product_id", "cluster_id", "starts"],
                condition=~Q(state="taken_back"),
                name="price_change_once",
            ),
            models.CheckConstraint(
                condition=Q(state__in=["planned", "on_shelf", "taken_back"]), name="price_change_state"
            ),
            models.CheckConstraint(
                condition=Q(source__in=["proposal", "suggestion", "experiment", "take_back"]),
                name="price_change_source",
            ),
            models.CheckConstraint(condition=Q(old_fils__gt=0, new_fils__gt=0), name="price_change_prices"),
        ]
        indexes = [
            models.Index(fields=["desk", "-id"], name="price_change_list"),
            models.Index(fields=["desk", "state", "starts"], name="price_change_due"),
        ]


class Label(models.Model):
    """Only the labels that did not answer at once; all others are right. What a label says at this moment follows from
    the clock (thaman/desks/labels.py). The tills get their prices once, in the night: until the next one they take the
    lower price for such a label, also when it has been put right in the meantime."""

    desk = models.ForeignKey(Desk, on_delete=models.DB_CASCADE)
    store_id = models.SmallIntegerField()
    product_id = models.SmallIntegerField()
    change = models.ForeignKey(PriceChange, null=True, on_delete=models.DB_SET_NULL)
    shows_fils = models.IntegerField()  # the old price, as long as the label is not right
    should_fils = models.IntegerField()
    till_fils = models.IntegerField()
    since = models.DateField()  # the day on which it was asked for the first time
    answers_on_try = models.SmallIntegerField(null=True)  # 2 or 3; null: never, somebody has to go there
    mended = models.BooleanField(default=False)

    class Meta:
        db_table = "label"
        constraints = [
            models.UniqueConstraint(fields=["desk", "store_id", "product_id"], name="label_once"),
            # Nobody pays more than the shelf says.
            models.CheckConstraint(
                condition=Q(till_fils__lte=models.F("shows_fils"))
                & Q(till_fils__lte=models.F("should_fils")),
                name="label_till",
            ),
        ]


# ---------------------------------------------------------------- fresh packs, lorries


class Markdown(models.Model):
    """The plan for the packs of one product in one store that go off on the same day. A plan that was approved goes on
    every evening until the last day; one that was rejected does not come back."""

    desk = models.ForeignKey(Desk, on_delete=models.DB_CASCADE)
    store_id = models.SmallIntegerField()
    product_id = models.SmallIntegerField()
    last_day = models.DateField()
    made_on = models.DateField()  # the morning of which the numbers are
    units = models.IntegerField()
    price_fils = models.IntegerField()
    steps = models.JSONField()
    money_fils = models.IntegerField()
    gain_over_nothing_fils = models.IntegerField()
    gain_over_usual_fils = models.IntegerField()
    state = models.CharField(max_length=10, default="open")
    decided_by = models.CharField(max_length=60, null=True)
    decided_on = models.DateField(null=True)
    limit_percent = models.SmallIntegerField(null=True)  # the most that a yes allows: later steps stay below
    details = models.JSONField()  # the rest of MarkdownPage

    class Meta:
        db_table = "markdown"
        constraints = [
            models.UniqueConstraint(
                fields=["desk", "store_id", "product_id", "last_day"], name="markdown_once"
            ),
            models.CheckConstraint(
                condition=Q(state__in=["open", "approved", "rejected", "over"]), name="markdown_state"
            ),
        ]
        indexes = [models.Index(fields=["desk", "state", "store_id"], name="markdown_list")]


class Lorry(models.Model):
    desk = models.ForeignKey(Desk, on_delete=models.DB_CASCADE)
    from_store_id = models.SmallIntegerField()
    to_store_id = models.SmallIntegerField()
    leaves = models.DateField()  # in the night after this day; its packs are on sale the morning after
    kilometres = models.FloatField()
    crates = models.FloatField()
    crates_max = models.SmallIntegerField()
    cost_fils = models.IntegerField()
    gain_fils = models.IntegerField()
    lines = models.JSONField()  # product_id, units, crates, gain_fils
    state = models.CharField(max_length=12, default="open")
    decided_by = models.CharField(max_length=60, null=True)
    decided_on = models.DateField(null=True)

    class Meta:
        db_table = "lorry"
        constraints = [
            models.UniqueConstraint(
                fields=["desk", "leaves", "from_store_id", "to_store_id"], name="lorry_once"
            ),
            models.CheckConstraint(
                condition=Q(state__in=["open", "approved", "on_the_road", "arrived", "rejected", "over"]),
                name="lorry_state",
            ),
            models.CheckConstraint(
                condition=~Q(from_store_id=models.F("to_store_id")), name="lorry_two_stores"
            ),
        ]


class StockCase(models.Model):
    """Too much of a product in a store this morning, and what can be done about it."""

    desk = models.ForeignKey(Desk, on_delete=models.DB_CASCADE)
    store_id = models.SmallIntegerField()
    product_id = models.SmallIntegerField()
    units = models.IntegerField()
    move_to_store_id = models.SmallIntegerField(null=True)
    move_fils = models.IntegerField(null=True)
    mark_down_fils = models.IntegerField()
    wait_fils = models.IntegerField()
    choice = models.CharField(max_length=10)

    class Meta:
        db_table = "stock_case"
        constraints = [
            models.UniqueConstraint(fields=["desk", "store_id", "product_id"], name="stock_case_once"),
            models.CheckConstraint(
                condition=Q(choice__in=["move", "mark_down", "wait"]), name="stock_case_choice"
            ),
        ]


class Balance(models.Model):
    """The stock of all stores this morning, in a few numbers."""

    desk = models.OneToOneField(Desk, primary_key=True, on_delete=models.DB_CASCADE)
    stores = models.JSONField()  # StoreStock of the contract
    empty_percent = models.FloatField()  # expected for the next week with the lorries
    empty_without_percent = models.FloatField()

    class Meta:
        db_table = "balance"


class Question(models.Model):
    """What only the science can answer while somebody waits: the web process asks, the worker answers. The same
    question gets the same answer until the day is over, so it is asked once."""

    desk = models.ForeignKey(Desk, on_delete=models.DB_CASCADE)
    day = models.DateField()
    asked = models.JSONField()
    answer = models.JSONField(null=True)
    trouble = models.CharField(max_length=300, null=True)  # why there is no answer, in words for a person
    created_at = models.DateTimeField(default=now)

    class Meta:
        db_table = "question"
        constraints = [models.UniqueConstraint(fields=["desk", "day", "asked"], name="question_once")]


# ---------------------------------------------------------------- laboratory, news, log


class LabRun(models.Model):
    desk = models.ForeignKey(Desk, on_delete=models.DB_CASCADE)
    state = models.CharField(max_length=10, default="waiting")
    percent = models.SmallIntegerField(default=0)
    weeks = models.SmallIntegerField()
    markets = models.SmallIntegerField()
    strategies = ArrayField(models.CharField(max_length=20))
    least_margin_percent = models.FloatField()
    largest_step_percent = models.FloatField()
    result = models.JSONField(null=True)
    created_at = models.DateTimeField(default=now)
    ended_at = models.DateTimeField(null=True)

    class Meta:
        db_table = "lab_run"
        constraints = [
            models.CheckConstraint(
                condition=Q(state__in=["waiting", "running", "done", "failed"]), name="lab_run_state"
            ),
            models.CheckConstraint(condition=Q(percent__gte=0, percent__lte=100), name="lab_run_percent"),
        ]
        indexes = [models.Index(fields=["desk", "-id"], name="lab_run_list")]


class News(models.Model):
    """One line of what happened, NewsItem of the contract."""

    desk = models.ForeignKey(Desk, on_delete=models.DB_CASCADE)
    day = models.DateField()
    code = models.CharField(max_length=20)
    count = models.IntegerField(null=True)
    percent = models.FloatField(null=True)
    fils = models.IntegerField(null=True)
    product_id = models.SmallIntegerField(null=True)
    category_id = models.SmallIntegerField(null=True)
    store_id = models.SmallIntegerField(null=True)
    rival_id = models.SmallIntegerField(null=True)
    experiment_id = models.BigIntegerField(null=True)
    event = models.CharField(max_length=20, null=True)

    class Meta:
        db_table = "news"
        indexes = [models.Index(fields=["desk", "-id"], name="news_list")]


class Log(models.Model):
    """Who did what, LogEntry of the contract. Only ever added to."""

    desk = models.ForeignKey(Desk, on_delete=models.DB_CASCADE)
    at = models.DateTimeField(default=now)
    market_day = models.DateField()
    role = models.CharField(max_length=10, null=True)  # null: the system by itself
    name = models.CharField(max_length=60)
    action = models.CharField(max_length=20)
    count = models.IntegerField(null=True)
    fils = models.IntegerField(null=True)
    product_id = models.SmallIntegerField(null=True)
    cluster_id = models.SmallIntegerField(null=True)
    store_id = models.SmallIntegerField(null=True)
    old_fils = models.IntegerField(null=True)
    new_fils = models.IntegerField(null=True)
    reason = models.CharField(max_length=20, null=True)
    note = models.CharField(max_length=280, null=True)
    rules = models.JSONField(null=True)  # RuleChanged of the contract

    class Meta:
        db_table = "log"
        indexes = [models.Index(fields=["desk", "-id"], name="log_list")]
