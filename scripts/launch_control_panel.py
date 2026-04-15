from __future__ import annotations

import argparse

from _bootstrap import ensure_src_path

ensure_src_path()

from arboretum_ml.control_panel import launch_control_panel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the local Arboretum control panel.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open a browser tab automatically.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    launch_control_panel(host=args.host, port=args.port, inbrowser=not args.no_browser)


if __name__ == "__main__":
    main()
