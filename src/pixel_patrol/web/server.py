"""``pixel-patrol-web``: serve the map UI (needs the ``web`` extra).

pixel-patrol-web --open            # http://127.0.0.1:8000
pixel-patrol-web --fake            # no openEO: instant placeholder reports (UI work, QA)
"""

from __future__ import annotations

import argparse
import logging
import os
import threading
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from pixel_patrol.settings import OpenEOSettings, Settings
from pixel_patrol.web.schemas import MAX_AREA_KM2

DEFAULT_CREDENTIALS = Path("~/openeo.cred").expanduser()


def build_parser() -> argparse.ArgumentParser:
    """Command-line options of ``pixel-patrol-web``."""
    parser = argparse.ArgumentParser(
        prog="pixel-patrol-web",
        description="Web UI: draw an area on a map, choose dates, run analyses, browse reports.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to serve the network")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output", type=Path, default=Path("outputs"), help="output directory")
    parser.add_argument(
        "--credentials",
        type=Path,
        help="openEO client-credentials file (default: $OPENEO_CREDENTIALS_FILE, "
        "else ~/openeo.cred if it exists)",
    )
    parser.add_argument(
        "--fake", action="store_true", help="do not call openEO; write placeholder reports"
    )
    parser.add_argument("--max-area", type=float, default=MAX_AREA_KM2, help="largest AOI, km²")
    parser.add_argument("--open", action="store_true", help="open the UI in a browser")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the web server; returns the process exit code."""
    args = build_parser().parse_args(argv)
    try:
        import uvicorn

        from pixel_patrol.web.app import create_app
    except ImportError as error:
        print(f"{error.name} is missing; install the web extra: pip install -e '.[web]'")
        return 1
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    # A server cannot do the interactive device login, so prefer client credentials.
    credentials = args.credentials
    use_default = not os.getenv("OPENEO_CREDENTIALS_FILE") and DEFAULT_CREDENTIALS.exists()
    if credentials is None and use_default:
        credentials = DEFAULT_CREDENTIALS
    openeo = OpenEOSettings.from_environment(credentials)
    auth = "none (fake runner)" if args.fake else openeo.auth_description
    print(f"openEO login: {auth}")

    shown_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    url = f"http://{shown_host}:{args.port}/"
    print(f"pixel-patrol UI at {url}" + (" (fake runner)" if args.fake else ""))
    if args.open:
        threading.Timer(1.0, webbrowser.open, (url,)).start()
    app = create_app(
        Settings(openeo, args.output),
        runner="fake" if args.fake else "pipeline",
        max_area_km2=args.max_area,
        auth_label=auth,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
