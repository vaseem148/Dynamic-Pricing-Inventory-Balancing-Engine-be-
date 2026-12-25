"""Works out the morning on which every visit begins and writes it into the repository:
`uv run python -m scripts.first_morning`

Needed after every change of the science or of the night; a test says so. It takes a minute or two, in a database of
its own on the development server."""

import os
import sys
from time import perf_counter
from typing import cast
from urllib.parse import urlsplit, urlunsplit

import django
import psycopg
from psycopg import sql


def main() -> None:
    from scripts import dev_db

    given = os.environ.get("DATABASE_URL")
    started = given is None and dev_db.start()
    address = urlsplit(given or f"postgresql://thaman:thaman@127.0.0.1:{dev_db.PORT}/thaman")
    name = f"thaman_first_morning_{os.getpid()}"
    with psycopg.connect(urlunsplit(address), autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            os.environ["DATABASE_URL"] = urlunsplit(address._replace(path=f"/{name}"))
            sys.stdout.write(_work() + "\n")
        finally:
            # Not WITH (FORCE): that asks for the right to stop the server's autovacuum, which otherwise goes by itself.
            admin.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))
    if started:
        dev_db.stop()


def _work() -> str:
    os.environ["SCIENCE"] = "real"
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "thaman.settings")
    django.setup()
    from django.core.management import call_command
    from django.db import connection
    from django.db.backends.postgresql.base import DatabaseWrapper

    from thaman.desks import first_morning
    from thaman.desks.first_start import belongs_to
    from thaman.night import first

    began = perf_counter()
    try:
        call_command("migrate", verbosity=0)
        first.build()
        size = first_morning.write(belongs_to("real"))
    finally:
        connection.close()
        # The pool would keep its connections, and the database could not be dropped.
        cast(DatabaseWrapper, connection).close_pool()
    return f"{first_morning.FILE.name}: {size / 1000:.0f} kB in {perf_counter() - began:.0f} seconds"


if __name__ == "__main__":
    main()
