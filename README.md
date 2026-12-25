# Thaman, the engine

**Every night Thaman learns how the customers of a supermarket react to its prices. It proposes tomorrow's prices and says why, takes a little off
what is about to go off, and sends lorries from stores that have too much to stores that have too little. People decide.** Thaman (ثمن, _price_) runs
the pricing desk of a chain in the UAE: 20 stores in Dubai, Sharjah and Abu Dhabi, 300 products, and Ramadan begins in a week.

This repository is the server: Python, Django, NumPy, PostgreSQL.
Web site (TanStack Start, React): **[Dynamic-Pricing-Inventory-Balancing-Engine-fe-](https://github.com/vaseem148/Dynamic-Pricing-Inventory-Balancing-Engine-fe-)**

> The chain "Tamra Markets", its brands, its staff and its numbers are made up, and its customers are simulated. That is the point of it: how they
> really react is known, so every guess and every rule here is graded against the truth, and the grades are shown on a page of the app.

[How good is it?](#how-good-is-it) · [Proof](#proof) · [Architecture](#architecture) · [Quick start](#quick-start) · [The market](#the-market) ·
[Learning](#learning) · [Prices](#prices) · [Markdowns](#markdowns) · [Lorries](#lorries) · [Experiments](#experiments) ·
[The service](#the-service) · [The law](#the-law) · [Measurements](#measurements) · [Security](#security) · [Tests](#tests) · [Deploy](#deploy) ·
[Limits](#limits)

## How good is it?

Measured in 8 other markets, for half a year, always with the same shoppers for both sides, against the price manager that the chain had before (cost plus the usual
margin, a look at each price every fourth week, offers). In brackets the range that holds the mean over such markets nine times out of ten.

| | |
| --- | --- |
| Profit with Thaman's prices | **+28.9 % (+27.5 to +30.3)** |
| "What everybody compares is always as cheap as in the cheapest other shop" | +17.6 % (+16.5 to +18.8) |
| "Never change a price" | +1.8 % (+0.2 to +3.4) |
| Fresh food thrown away, with Thaman's markdowns | 0.94 % of the sales instead of 1.55 % |
| Guess of a price reaction against the truth, 1,200 products and quarters | typically off by 0.18 (the reactions go from 1.3 to 6.2, 3.0 on average); 0.15 to 0.17 in five markets it was never tuned on |
| The same with a plain regression | typically off by 1.2, and 0.76 too low on average |
| "Nine times out of ten" holds | in 89 of 100 cases, 86 to 92 in the five others; with the plain regression in 31 |
| An experiment without any difference, looked at every day for six weeks, calls a false winner | in 2.5 of 100 cases (2,160 experiments in nine markets); with a range that is made for a single look in 32 of 100 |

Two things belong beside the first number. Four of these markets were used while the rules for prices were made; in the four others the gain is +30.0 %. And most of it
comes from customers who come more often because the prices that they know by heart are low: in this simulation 1 % on those brings 5 % more visits, and the other shops hardly answer. A real shop would
have to measure that first.

`uv run python -m science.prepare lab truth` makes the profit and the guesses again.

## Proof

| Claim | What tries to break it |
| --- | --- |
| What decides does not see the truth | a test reads every import: [`test_boundaries.py`](tests/science/test_boundaries.py) |
| A range that promises nine out of ten keeps it | 1,200 reactions in the demo and as many in each of five markets on which nothing was tuned: [`grade.py`](science/learn/grade.py) |
| A manager who takes more when people want more does not fool the learning | the same made-up town with and without his habit; a plain regression falls for it: [`test_learn.py`](tests/science/test_learn.py) |
| No other plan for the last packs brings more | every possible staircase for six packs and four days is tried: [`test_markdowns.py`](tests/science/test_markdowns.py) |
| No other load for the lorries brings more | every load of two lorries between three stores is tried: [`test_balance.py`](tests/science/test_balance.py) |
| Every proposal keeps every rule | shops in which a lot has gone wrong, with any limits; and the night and the day, each with code of its own, have to agree about every price of every ladder: [`test_prices.py`](tests/science/test_prices.py), [`test_rulebook.py`](tests/service/test_rulebook.py) |
| Whoever looks at an experiment every day is not fooled | 4,000 made-up experiments without any difference, looked at every day for six weeks: at most 5 of 100 cry out; with the usual range more than 25: [`test_experiments.py`](tests/science/test_experiments.py) |
| A night happens as a whole or not at all, and once | the worker dies in the middle; two workers take the same night; a job comes a day too late: [`test_night.py`](tests/service/test_night.py) |
| A decision is in time or refused, never lost | two people decide at the same moment, somebody decides while the doors close: [`test_proposals.py`](tests/service/test_proposals.py) |
| Nobody pays more than the shelf says | a label that does not answer, with a price that rises and one that falls: [`test_night.py`](tests/service/test_night.py) |
| The same decisions give the same days | a market played again, compared to the last loaf: [`test_live.py`](tests/science/test_live.py) |
| Nobody gets at another desk | every operation of the contract with every role, without a session, from another site and with the numbers of another desk: [`test_rights.py`](tests/service/test_rights.py) |
| The contract is true | every answer that a test of the service gets, errors too, is held against the OpenAPI document |
| The web server never loads the science | it has to fit beside its worker in 512 MB: [`test_what_the_web_loads.py`](tests/api/test_what_the_web_loads.py) |

## Architecture

```mermaid
flowchart LR
  B["Web site"] -- "HTTP" --> W
  W -- "live stream" --> B
  subgraph web ["web process: Django, Ninja"]
    W["Operations, rights,<br/>clock, stream"]
  end
  subgraph worker ["worker process: Procrastinate"]
    N["Nights of the desks"]
    L["Laboratory"]
  end
  subgraph science ["science: plain NumPy, no Django"]
    M["market<br/><i>knows the truth</i>"]
    E["learn"]
    D["decide"]
  end
  W <--> DB[("PostgreSQL<br/>rows, queue, NOTIFY")]
  N <--> DB
  L <--> DB
  N & L --> E & D
  N & L --> M
  E -. "may not look" .-x M
  D -. "may not look" .-x M
```

- **The part that decides cannot cheat.** [`science/market`](science/market) knows what every shopper likes. [`science/learn`](science/learn) and
  [`science/decide`](science/decide) only get what a shop has: its books. A test reads the imports and fails if one of them looks behind the curtain.
- **A visitor is a list of decisions, not a pile of numbers.** All dice of the market are fixed by market and day, so the first evening plus the
  decisions of each day give the same sales again, to the last loaf. That is how a desk comes back after a restart, and how the first page can say what
  the *same* customers would have spent under the old rule on the *same* day.
- **Two processes, one container, one database.** The web process never loads NumPy. The worker does the nights. They meet in PostgreSQL only: the queue is
  a table ([Procrastinate](https://procrastinate.readthedocs.io)), and news travel with `NOTIFY`, so nobody hears of something that was not committed.
- **The contract is the code.** Types in [`thaman/contract`](thaman/contract), operations in [`thaman/routes`](thaman/routes); the OpenAPI document comes out
  of them, the types of the web site come out of that, and every answer that a test gets is held against it.

| Concern | Choice |
| --- | --- |
| Language | Python 3.12, mypy strict, ruff |
| Web | Django 6 with Django Ninja on uvicorn, psycopg 3 |
| Jobs | Procrastinate, a queue inside of PostgreSQL |
| Science | NumPy and SciPy; no machine-learning library, the estimators are in here |
| Lorries | OR-Tools, minimum-cost flow |
| Tests | pytest, Hypothesis |

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and nothing else: it brings Python, and the development database comes as a package.

```bash
git clone https://github.com/vaseem148/Dynamic-Pricing-Inventory-Balancing-Engine-be- thaman-api && cd thaman-api
uv sync
uv run python -m scripts.dev_db start    # PostgreSQL on port 55020, data in .pgdata
uv run python -m thaman                  # http://localhost:4020/api/v1/docs, with its worker
uv run python scripts/smoke.py           # a visitor: comes in, approves a price, ends the day, finds it on the shelf
```

Nothing has to be set; [`.env.example`](.env.example) says what can be. `SECONDS_PER_DAY=10` makes the days short. Then start the
[web site](https://github.com/vaseem148/Dynamic-Pricing-Inventory-Balancing-Engine-fe-) and take a seat at the desk with one click.

The science runs without a server and without a database:

```bash
uv run python -m science.prepare --list     # everything that is slow and done once: two years, what was learned, the laboratory
```

## The market

[`science/market`](science/market) is a small town of 6,000 households. Each of them has its likings, its quarter, its own idea of what rice should cost, and
dice that are fixed for every day whatever the shop does. They come one after the other, choose among what is still on the shelf, and go without or take the
neighbour when it is empty. Three other shops follow their costs and look a little at ours. Suppliers sometimes bring less. The calendar is the real one:
Ramadan, both Eids, Dubai Shopping Festival, White Friday, back to school, pay day, the heat.

Two years of it lie behind the first morning, under the **old price manager**. He is decent, and he has a habit that ruins every simple analysis: when
something sells well, he takes a little more for it. So high prices and high sales come together in his books, and whoever just compares them concludes that
prices hardly matter.

## Learning

[`science/learn`](science/learn) gets those books and nothing else.

1. **Which product of a group people take** ([`within.py`](science/learn/within.py)). Whatever makes people want rice this week moves all the rice, not one bag
   against the other. So the split inside of a group shows the pull of a price, and nobody has to explain the week. A multinomial logit with one liking for each
   store, solved for all groups at once by Newton's method, with people who remember old prices and mind a step up more than a step down.
2. **How many a whole group wins or loses** ([`outside.py`](science/learn/outside.py)). Here the habit of the old manager bites, so only those price moves count
   that had nothing to do with demand: the supplier's costs, prices that were tried for their own sake, and offers that are planned long before. (Instruments, in a
   regression in two stages with moods that last for weeks.)
3. **Learning from the neighbours** ([`pool.py`](science/learn/pool.py)). One product in one quarter says little. How alike the products of a group are, the groups of
   a category and the quarters of the town, is learned too (REML), and each number moves towards its neighbours, the further the less it had to say for itself.
4. **Days, events, seasons, stickers** ([`days.py`](science/learn/days.py), [`stickers.py`](science/learn/stickers.py)), and how much each store sells of each product on a
   usual day, followed by a filter that moves every night ([`levels.py`](science/learn/levels.py)).

Every belief has a range, and everything that is decided uses a hundred beliefs that are all possible instead of the one that is most likely.
[`grade.py`](science/learn/grade.py) is the only file that may look at the truth, and only to say how far off the others were.

## Prices

Each category has its evening of the week. Then every product gets a ladder of prices that may stand on a label (.50, .75, .95, .99, whole dirhams), and for each of
them one question: what would the *whole group* earn in the coming weeks, with the events in them, with people who are surprised at first and with buyers who
go to the product beside it?

- **A shop that raises everything earns more for a while and loses its customers later.** So two baskets of each category, what everybody compares and what people
  buy, may not get dearer than their costs. Room in a basket is scarce, and what is scarce has a price: who goes up pays for the room, who comes down is paid
  for it (a Lagrange multiplier).
- **Low prices bring people.** Everybody knows a few prices by heart, and where these are low people come more often. How much more is learned too
  ([`visits.py`](science/learn/visits.py)), and it counts for a price only as far as the shop has seen it: the shop goes on step by step, one percent beyond what it knows.
- **Rules** ([`thaman/contract/rules.py`](thaman/contract/rules.py)): a least margin, the largest step, distance to the other shops for what everybody compares, products that need a
  permission, and only what is better with the wished certainty.
- **The reasons are not written by hand** ([`reasons.py`](science/decide/reasons.py)). One thing after the other is left out (the cost had not moved, people reacted like for other
  products) and the best price is searched again. What moves it most is the first reason.

A price that is on the shelf is graded afterwards: what would the same buyers have taken at the old price, on the same days? ([`since.py`](science/decide/since.py))

## Markdowns

Seven yoghurts, two days left. How many will be asked for tomorrow is not known, only how likely each number is. So the plan is worked out backwards from the last
evening, for every number of packs that may be left on every morning ([`markdowns.py`](science/decide/markdowns.py)). A percentage never goes down again, and what a reduced pack takes
away from the full price beside it counts as a cost. Beside every plan stands what the old rule (30 % at the end) and doing nothing would bring.

Every evening the plan is asked again with what is really left. It never goes above what a person has approved.

## Lorries

Head office spreads the goods of a season by a fixed key, so one store drowns in dates while the other has none. Every pack has a worth where it lies: a sale that would
be lost, or only its own cost on a later order. Which packs go where is a flow at the least cost through the network of the stores. A lorry costs its way there and
back and an evening's work; what does not pay for itself does not leave ([`balance.py`](science/decide/balance.py)). For each surplus the page shows three amounts: move it, mark it down, wait.

## Experiments

When the books cannot say it, the shop can ask: price A in some stores, price B in others like them ([`experiments.py`](science/decide/experiments.py)).

- **Pairs** of stores alike in what they earned before; a coin says who gets B.
- **Each store is compared with itself first** (CUPED), so most of the noise is gone before the experiment begins.
- **A range that holds for every day somebody looks.** With the usual range for a single look, whoever looks every day finds a winner sooner or later, also where
  there is none.
- It ends by itself when even the best end of the range does harm.

## The service

- **The night** ([`close.py`](thaman/night/close.py)): the doors close, the day is shopped, and the next morning is written in one transaction. A worker that dies in the middle has done nothing;
  two workers with the same night finish it once.
- **The clock** ([`clock.py`](thaman/desks/clock.py)) is four columns and no timer: a day passes in two minutes while somebody looks, and the time stands still when nobody does.
- **A desk of your own** is a copy of the first morning, made inside of the database (a few megabytes in half a second). Nobody sees what you decide.
- **Every decision locks the desk first.** So it is either in the night that begins at this moment, or it is refused as `too_late`; it is never lost, and two people who decide
  about the same price at the same moment do it one after the other.
- **Shelf labels** behave like real ones: 97 of 100 answer at once, two at a second or third try, one is silent until somebody goes there. Until then the till takes the
  lower of the two prices.
- **Files** for others: `exports/tills.csv` for the tills of a store, `exports/shop.json` for a shop on the net.
- **Stream** ([`stream`](thaman/stream)): one connection listens in PostgreSQL for all browsers. A browser gets in with a ticket that is torn at the door.

## The law

Rises of nine groups of basic goods (cooking oil, eggs, dairy, rice, sugar, poultry, legumes, bread, wheat) need the permission of the UAE Ministry of Economy, with at
least six months between two rises ([Ministerial Decision 246 of 2024](https://www.moet.gov.ae), "new pricing policy for nine categories of essential consumer goods",
in force since 2 January 2025). Thaman never lets them rise unless the manager says that the permission is there, and says so beside every price that this holds down. Prices per
unit stand on every label (Decision 245 of 2024). Prices include 5 % VAT. This is what a developer understood from public sources in December 2026; no lawyer has checked it.

**One thing it does not do, on purpose:** prices for single persons. Everybody in front of the same shelf pays the same.

## Measurements

On a laptop (Ryzen 7 5825U) that had nothing else to do:

| | |
| --- | --- |
| First start with an empty database, until the first visitor can come in | 3.3 s |
| A desk of your own, from the click to the answer | 0.5 s for the first one, then 0.15 s |
| What the pages ask for: proposals, markdowns, lorries, price changes, products | 7, 25, 12, 12, 34 ms |
| A night: 6,000 households shop, the model learns, and the next proposals, plans and lorries are written | 2 s (1.8 to 2.9 s in six nights); 8 to 9 s beside other heavy work |
| Memory after some nights: web process, worker | 90 to 109 MB, 220 to 259 MB |

## Security

- **Sessions** are 256 random bits in an httpOnly cookie; the database only has their hash. They end after seven days; a desk that nobody has looked at for two days is thrown away with everything in it.
- **Writing** is only possible from the web sites in `WEB_ORIGINS`; a request without an origin of theirs is refused, whatever cookie it carries.
- **Rights** live in one table ([`rights.py`](thaman/desks/rights.py)): each operation asks for its right, and a store manager gets the own store, whatever is asked for. A test walks through
  every operation with every role.
- **The live stream** opens with a ticket that is signed, works once and for thirty seconds. Eight streams for one desk are the most.
- **Limits** count in the database before anything is done, so requests of the same moment cannot slip through together: new desks per address, laboratory runs per address and at a time.
- **The address of a visitor** is only believed when the web site has signed for it with the secret that both have.
- Every error is a problem document with a code (RFC 9457); nothing of the inside is in it. In production the server does not start with the secret of the development.

## Tests

```bash
uv run ruff format --check . && uv run ruff check .
uv run mypy thaman science scripts tests        # strict
uv run pytest tests/science                     # the market, the learning and the decisions: no database
uv run pytest tests --ignore=tests/science      # the service, on a real PostgreSQL
```

331 tests. Those of the service need a database: the one from the quick start, or `TEST_DATABASE_URL`. They speak HTTP with the application, and every answer is held
against the OpenAPI document, errors too. Those of the science try to break a law instead of repeating an example: packs neither appear nor vanish, an estimator is compared with the ones of
`statsmodels` and `linearmodels`, an optimum with every other possibility.

What is slow has been done once and is committed in [`science/data`](science/data): two years of the market, what was learned from them, the laboratory. A test says when it does not belong to the
code any more; `uv run python -m science.prepare` makes it again, byte for byte.

## Deploy

One container ([`Dockerfile`](Dockerfile)) with the web server and its worker, and one PostgreSQL. It is made for a free host with 512 MB, and the checks on GitHub start it with exactly that much:
an empty database is filled, a visitor comes in, a night passes. [`render.yaml`](render.yaml) describes it for Render, with a free database at Neon.

1. Create a project at Neon in Frankfurt. Take the **direct** address, not the one with `-pooler`: the live stream listens on a connection that stays open.
2. Create a Blueprint at Render from this repository and enter `DATABASE_URL`, `WEB_ORIGINS` (the address of the web site: only it may write), `PUBLIC_URL` (the address of this
   service as a browser sees it) and `PROXY_SECRET` (`openssl rand -hex 32`; the web site gets the same one).
3. The server sets up its tables and reads the first morning by itself. `/api/v1/health` says when it is ready.

Anywhere else: `docker build -t thaman-api .` and the same variables, plus `SECRET_KEY`.

## Limits

- **The market is a model.** Its shoppers behave as its author believes that shoppers behave, and the learning uses the same kind of formula. The grades say how well the method finds what is
  there; they do not say how a real supermarket would react.
- The laboratory compares rules in simulated markets, and only their prices and markdowns: lorries are not in it. After half a year the gain is still growing, so it is no steady state.
- Many experiments end without a clear answer after four weeks. Then the page says so; it does not name a winner.
- A price that is on the shelf is graded with a model too: what it left to other prices is taken from the proposal and not measured.
- One currency, one chain, sixty days. Prices belong to clusters of stores, not to single ones; there is no price by the hour and none for single customers.
- Lorries go from one store to another and back, without a tour over several.
- Everything on this server is deleted: a desk after two days, the oldest ones earlier when many visitors come.
- The Arabic names were written with care but not by a native speaker.

## License

[MIT](LICENSE)
