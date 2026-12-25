"""Writes the tests that failed on the page of the run, where everybody can read them without opening the log:
`python .github/what_failed.py report.xml`"""

import sys
import xml.etree.ElementTree as Tree
from pathlib import Path


def say(where: str, title: str, text: str) -> None:
    title = title.replace("%", "%25").replace(":", "%3A").replace(",", "%2C").replace("\n", " ")
    text = text[-1800:].replace("%", "%25").replace("\r", "").replace("\n", "%0A")
    sys.stdout.write(f"::error {where}title={title}::{text}\n")


def main() -> None:
    report = Path(sys.argv[1])
    if not report.exists():
        say("", "The tests did not run", "There is no report: see the log of the step before.")
        return
    for case in Tree.parse(report).iter("testcase"):  # noqa: S314 - written by our own tests a moment ago
        for what in [*case.findall("failure"), *case.findall("error")]:
            file = Path(*(case.get("classname") or "").split(".")).with_suffix(".py")
            where = f"file={file.as_posix()}," if file.exists() else ""
            say(where, case.get("name") or "", what.text or what.get("message") or "")


if __name__ == "__main__":
    main()
