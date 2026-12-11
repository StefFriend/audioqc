"""Allow ``python -m audioqc``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
