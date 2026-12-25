"""A visitor of a running server, from the first page to the next morning: `python scripts/smoke.py http://localhost:4020`

Only the standard library, so that it runs beside a container. Any answer that is not expected ends it with an error."""

import json
import sys
from http.client import HTTPConnection, HTTPSConnection
from time import monotonic, sleep
from typing import Any
from urllib.parse import urlsplit


class Visitor:
    def __init__(self, server: str, origin: str) -> None:
        self.server, self.origin = urlsplit(server), origin
        self.cookie = ""

    def ask(self, method: str, path: str, body: object = None) -> Any:
        kind = HTTPSConnection if self.server.scheme == "https" else HTTPConnection
        connection = kind(self.server.netloc, timeout=60)
        headers = {"Origin": self.origin, "Content-Type": "application/json", "Cookie": self.cookie}
        connection.request(method, f"/api/v1{path}", json.dumps(body) if body is not None else None, headers)
        answer = connection.getresponse()
        text, cookie = answer.read(), answer.getheader("Set-Cookie")
        connection.close()
        if answer.status >= 400:
            raise SystemExit(f"{method} {path}: {answer.status} {text[:500].decode(errors='replace')}")
        if cookie:
            self.cookie = cookie.split(";")[0]
        return json.loads(text) if text and "json" in (answer.getheader("Content-Type") or "") else text


def say(what: str, since: float) -> None:
    sys.stdout.write(f"{monotonic() - since:6.1f} s  {what}\n")
    sys.stdout.flush()


def wait_until_it_answers(visitor: Visitor, began: float) -> None:
    while True:
        try:
            health = visitor.ask("GET", "/health")
        except OSError:  # nobody listens yet
            health = None
        if health and health["status"] == "ok":
            return
        if monotonic() - began > 600:
            raise SystemExit(f"after ten minutes: {health}")
        sleep(1)


def main() -> None:
    server = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:4020"
    visitor = Visitor(server, sys.argv[2] if len(sys.argv) > 2 else "http://localhost:3020")
    began = monotonic()
    wait_until_it_answers(visitor, began)
    say("the server is ready", began)

    began = monotonic()
    me = visitor.ask("POST", "/session", {"role": "manager"})
    say(f"signed in as {me['name']}, on {me['clock']['day']}", began)
    for path in ("/today", "/products", "/proposals?state=open", "/markdowns", "/balance", "/experiments"):
        visitor.ask("GET", path)
    say("looked at six pages", began)

    chosen = visitor.ask("GET", "/proposals?state=open")["items"][0]
    decision = visitor.ask("POST", "/proposals/decide", {"ids": [chosen["id"]], "decision": "approve"})
    assert decision["done"] == 1, decision

    began = monotonic()
    visitor.ask("POST", "/clock/next")
    while (clock := visitor.ask("GET", "/session")["clock"])["day"] == me["clock"]["day"] or clock["closing"]:
        if monotonic() - began > 300:
            raise SystemExit(f"the night does not end: {clock}")
        sleep(0.2)
    say(f"the next morning is {clock['day']}", began)

    product = visitor.ask("GET", f"/products/{chosen['product_id']}")
    price = next(one for one in product["clusters"] if one["cluster_id"] == chosen["cluster_id"])[
        "price_fils"
    ]
    assert price == chosen["new_fils"], f"{price} on the shelf, {chosen['new_fils']} approved"
    say(f"the approved price is on the shelf: {chosen['now_fils']} -> {price} fils", began)


if __name__ == "__main__":
    main()
