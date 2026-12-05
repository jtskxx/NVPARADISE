import sys

if sys.version_info < (3, 10):
    print(
        "nvparadise: Python 3.10 or newer is required. On Ubuntu 20.04, HiveOS or "
        "another host with an older system Python, install an isolated runtime at "
        "/opt/nvparadise-python; keep the system Python unchanged.",
        file=sys.stderr,
    )
    raise SystemExit(1)

from nvparadise.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
