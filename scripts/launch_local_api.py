from __future__ import annotations

import argparse
import os

from _bootstrap import ensure_src_path

ensure_src_path()

os.environ.setdefault("MPLBACKEND", "Agg")

import uvicorn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the local Arboretum ML API.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    uvicorn.run("arboretum_ml.api.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
