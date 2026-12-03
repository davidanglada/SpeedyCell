"""Start the local editor after installing SpeedyCell (python -m pip install -e .)."""

import sys

try:
    from speedycell.cli import main
except ImportError as exc:
    raise SystemExit("Install SpeedyCell first: python -m pip install -e .") from exc

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "serve", *sys.argv[1:]]
    main()
