"""Writes the API document, for the types of the web site: `python -m scripts.openapi openapi.json`"""

import json
import os
import sys
from pathlib import Path

import django


def main() -> None:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "thaman.settings")
    django.setup()
    from thaman.api import api

    # Through JSON and back: some keys are only strings after that.
    document = json.dumps(json.loads(json.dumps(api.get_openapi_schema(), default=str)), indent=1)
    Path(sys.argv[1]).write_text(document + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
