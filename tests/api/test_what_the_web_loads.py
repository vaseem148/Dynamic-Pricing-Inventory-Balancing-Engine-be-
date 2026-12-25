"""The web process answers questions and never works anything out: it has no use for NumPy, which costs half of its memory
and a second of its start."""

import subprocess
import sys

LOADS = """
import django
django.setup()
import sys
import thaman.asgi, thaman.urls
print(sorted({name.split(".")[0] for name in sys.modules} & {"numpy", "scipy"}))
print(sorted(name for name in sys.modules if name.startswith(("science.market", "science.learn", "science.decide"))))
"""


def test_the_web_process_starts_without_the_science() -> None:
    told = subprocess.run([sys.executable, "-c", LOADS], capture_output=True, text=True, check=True)
    assert told.stdout.splitlines()[-2:] == ["[]", "[]"]
