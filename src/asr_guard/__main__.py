"""Module entry point enabling `python -m asr_guard <command>`."""

import sys

from asr_guard.interfaces.cli import main

if __name__ == "__main__":
    sys.exit(main())
