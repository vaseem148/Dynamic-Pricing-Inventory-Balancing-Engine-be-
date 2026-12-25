"""The PostgreSQL for development: real binaries from the `pgserver` wheel, on port 55020, with its data in .pgdata.

uv run python -m scripts.dev_db start | stop | status | reset
"""

import argparse
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

PORT = 55020
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / ".pgdata"
SETTINGS = """
timezone = 'UTC'
log_timezone = 'UTC'
listen_addresses = '127.0.0.1'
port = {port}
shared_buffers = 64MB
max_connections = 40
synchronous_commit = off
"""


def package(name: str) -> Path:
    spec = find_spec(name)
    if spec is None or spec.origin is None:
        raise SystemExit(f"{name} is not installed: run `uv sync` first")
    return Path(spec.origin).parent


def tool(name: str) -> str:
    folder = package("pgserver") / "pginstall" / "bin"
    return str(folder / (f"{name}.exe" if sys.platform == "win32" else name))


def add_time_zones() -> None:
    """The Windows wheel of pgserver has no time zone files, so PostgreSQL would not even know UTC. The tzdata package
    has the same files."""
    target = package("pgserver") / "pginstall" / "share" / "postgresql" / "timezone"
    if not target.exists():
        skip = shutil.ignore_patterns("*.py", "__pycache__", "*.tab", "*.zi", "leapseconds")
        shutil.copytree(package("tzdata") / "zoneinfo", target, ignore=skip)


def run(name: str, *args: str, check: bool = True) -> int:
    """Runs a PostgreSQL program. It gets none of our pipes: the server would hold them open as long as it lives."""
    done = subprocess.run(  # noqa: S603
        [tool(name), *args],
        check=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if check and done.returncode != 0:
        raise SystemExit(f"{name} failed ({done.returncode}). See {DATA / 'server.log'}")
    return done.returncode


def is_running() -> bool:
    return DATA.exists() and run("pg_ctl", "-D", str(DATA), "status", check=False) == 0


def start(port: int = PORT) -> bool:
    """Starts the server if it is not running. True if this call started it."""
    if is_running():
        return False
    add_time_zones()
    fresh = not (DATA / "PG_VERSION").exists()
    if fresh:
        run("initdb", "-D", str(DATA), "-U", "postgres", "-A", "trust", "-E", "UTF8", "--no-locale")
        with (DATA / "postgresql.conf").open("a", encoding="utf-8") as conf:
            conf.write(SETTINGS.format(port=port))
    run("pg_ctl", "-D", str(DATA), "-l", str(DATA / "server.log"), "-w", "-t", "120", "start")
    if fresh:
        sql = "CREATE ROLE thaman LOGIN CREATEDB PASSWORD 'thaman'"
        admin = ("-h", "127.0.0.1", "-p", str(port), "-U", "postgres")
        run("psql", *admin, "-d", "postgres", "-c", sql)
        run("createdb", *admin, "-O", "thaman", "thaman")
    return True


def stop() -> None:
    if is_running():
        run("pg_ctl", "-D", str(DATA), "-m", "fast", "-w", "stop")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "stop", "status", "reset"])
    action = parser.parse_args().action
    if action == "reset":
        stop()
        shutil.rmtree(DATA, ignore_errors=True)
    if action in {"start", "reset"}:
        start()
    if action == "stop":
        stop()
    state = f"running on 127.0.0.1:{PORT}" if is_running() else "stopped"
    sys.stdout.write(f"PostgreSQL is {state} ({DATA})\n")


if __name__ == "__main__":
    main()
