"""Command-line interface."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import typer
from rich.console import Console

from pixel_patrol.config import Settings

app = typer.Typer(help="Sentinel-2 change detection for a GeoJSON area.", no_args_is_help=True)
console = Console()


def _settings(config: Path | None, credentials: Path | None) -> Settings:
    s = Settings.load(config)
    if credentials:
        s.openeo.apply_credentials_file(credentials)
        s.openeo.auth_method = "client_credentials"
    return s


@app.command()
def analyze(
    geojson: Path = typer.Argument(..., exists=True, help="AOI polygon (GeoJSON file)"),
    since: str = typer.Option("last month", "--since", "-s",
                              help="'last week|month|year', '10d', '6m', or 'YYYY-MM-DD..YYYY-MM-DD'"),
    config: Path | None = typer.Option(None, "--config", "-c", help="YAML settings file"),
    model: str | None = typer.Option(None, help="baseline | tessera | custom"),
    weights: Path | None = typer.Option(None, help="Model checkpoint"),
    max_cloud: float | None = typer.Option(None, help="Max scene cloud cover %"),
    output: Path | None = typer.Option(None, "--output", "-o"),
    credentials: Path | None = typer.Option(
        None, "--credentials", help="File with 'client id:' / 'client secret:' lines"),
    comparison: str | None = typer.Option(None, help="auto | split | year_over_year"),
    verbose: bool = typer.Option(False, "-v"),
):
    """Fetch imagery, segment, and summarize what changed."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING)
    from pixel_patrol.pipeline import run

    s = _settings(config, credentials)
    if comparison:
        s.comparison = comparison
    if model:
        s.model.name = model
    if weights:
        s.model.weights = weights
    if max_cloud is not None:
        s.openeo.max_cloud_cover = max_cloud
    if output:
        s.output_dir = output

    with console.status("Fetching Sentinel-2 and analysing..."):
        result = run(geojson, since, s)
    console.print(result["summary"], markup=False, highlight=False)
    console.print(f"\n[dim]Saved to {s.output_dir}/{result['aoi']}/[/dim]")


@app.command()
def patrol(
    geojson: Path = typer.Argument(..., exists=True, help="AOI polygon (GeoJSON file)"),
    since: str = typer.Option("last 3 months", "--since", "-s",
                              help="'last 3 months', '6w', '1y', 'YYYY-MM-DD..YYYY-MM-DD'"),
    reference: str | None = typer.Option(
        None, "--reference", "-r",
        help="Compare with: a year ('2021' = same calendar period), '1y', or a date range"),
    config: Path | None = typer.Option(None, "--config", "-c"),
    credentials: Path | None = typer.Option(None, "--credentials"),
    model: str | None = typer.Option(None, help="land-change model: baseline | tessera"),
    no_s1: bool = typer.Option(False, "--no-s1", help="Skip Sentinel-1 radar"),
    open_report: bool = typer.Option(False, "--open", help="Open the report in a browser"),
    verbose: bool = typer.Option(False, "-v"),
):
    """Find large objects (e.g. parked aircraft) on hard surfaces and report what changed."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from pixel_patrol.pipeline import patrol as run_patrol

    s = _settings(config, credentials)
    if model:
        s.model.name = model
    with console.status("Fetching Sentinel-1/2 and analysing..."):
        result = run_patrol(geojson, since, reference, s, use_s1=not no_s1)
    console.print(result["summary"], markup=False, highlight=False)
    console.print(f"\n[bold]Report:[/bold] {result['report']}")
    if open_report:
        import webbrowser

        webbrowser.open(Path(result["report"]).resolve().as_uri())


@app.command()
def compare(
    geojson: Path = typer.Argument(..., exists=True, help="AOI polygon (GeoJSON file)"),
    period: list[str] = typer.Option(..., "--period", "-p",
                                     help="Repeat: 2020-02 (month), 2021 (year) or a date range"),
    config: Path | None = typer.Option(None, "--config", "-c"),
    credentials: Path | None = typer.Option(None, "--credentials"),
    open_report: bool = typer.Option(False, "--open"),
    verbose: bool = typer.Option(False, "-v"),
):
    """Compare several periods of any site (garrison, depot, port...) with radar + optical."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from pixel_patrol.pipeline import compare_site

    s = _settings(config, credentials)
    with console.status("Fetching and comparing periods..."):
        result = compare_site(geojson, period, s)
    console.print(result["summary"], markup=False, highlight=False)
    console.print(f"\n[bold]Report:[/bold] {result['report']}")
    if open_report:
        import webbrowser

        webbrowser.open(Path(result["report"]).resolve().as_uri())


@app.command(name="buildup")
def buildup_cmd(
    geojson: Path = typer.Argument(..., exists=True, help="AOI polygon (GeoJSON file)"),
    start: str = typer.Option(..., "--from", help="First month, e.g. 2021-01"),
    end: str = typer.Option(..., "--to", help="Last month, e.g. 2022-02"),
    baseline: str = typer.Option(
        "previous_month", "--baseline", "-b",
        help="previous_month (month after month) | first_month (vs. --from) | previous_year"),
    no_fallback: bool = typer.Option(False, "--no-fallback",
                                     help="Don't rescan with high sensitivity when nothing is found"),
    config: Path | None = typer.Option(None, "--config", "-c"),
    credentials: Path | None = typer.Option(None, "--credentials"),
    open_report: bool = typer.Option(False, "--open"),
    verbose: bool = typer.Option(False, "-v"),
):
    """Month by month: does radar show new metal/structures? Optical confirms."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from pixel_patrol.pipeline import buildup

    s = _settings(config, credentials)
    with console.status("Fetching and analysing month by month..."):
        result = buildup(geojson, start, end, s, baseline=baseline, fallback=not no_fallback)
    console.print(result["summary"], markup=False, highlight=False)
    console.print(f"\n[bold]Report:[/bold] {result['report']}")
    if open_report:
        import webbrowser

        webbrowser.open(Path(result["report"]).resolve().as_uri())


@app.command()
def view(
    path: Path = typer.Argument(Path("outputs"), help="Output dir or a report.html"),
    port: int = typer.Option(8765, help="Local port"),
):
    """Serve reports locally and open them in the browser (index of all runs)."""
    import functools
    import http.server
    import webbrowser

    root = path.parent if path.is_file() else path
    target = path.name if path.is_file() else _write_index(root)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as srv:
        url = f"http://127.0.0.1:{port}/{target}"
        console.print(f"Serving {root} at [bold]{url}[/bold] (Ctrl+C to stop)")
        webbrowser.open(url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass


def _write_index(root: Path) -> str:
    import html

    reports = sorted(root.rglob("report.html"), key=lambda p: p.stat().st_mtime, reverse=True)
    items = "".join(
        f'<li><a href="{html.escape(str(p.relative_to(root)))}">{html.escape(str(p.parent.relative_to(root)))}</a></li>'
        for p in reports) or "<li>No reports yet. Run <code>pixel-patrol patrol</code>.</li>"
    (root / "index.html").write_text(
        f"<!doctype html><meta charset=utf-8><title>pixel-patrol reports</title>"
        f"<style>:root{{color-scheme:dark}} body{{font-family:system-ui;max-width:900px;margin:2em auto;"
        f"background:#0f1115;color:#e6e6e6}} a{{color:#8ab4f8}} a:visited{{color:#c58af9}}</style><body>"
        f"<h1>pixel-patrol reports</h1><ul>{items}</ul></body>")
    return "index.html"


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind address (0.0.0.0 to expose on the network)"),
    port: int = typer.Option(8000, help="Port"),
    config: Path | None = typer.Option(None, "--config", "-c"),
    credentials: Path | None = typer.Option(
        None, "--credentials",
        help="openEO client-credentials file. Default: $OPENEO_CREDENTIALS_FILE, else ~/openeo.cred if it exists"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Output dir (default: outputs)"),
    fake: bool = typer.Option(False, "--fake", help="Don't call openEO; produce placeholder reports "
                              "(UI development and automated QA)"),
    max_area: float = typer.Option(250.0, help="Largest AOI accepted, km²"),
    open_browser: bool = typer.Option(False, "--open", help="Open the UI in a browser"),
):
    """Web UI: draw an area on a map, choose dates, run analyses, browse reports."""
    try:
        import uvicorn

        from pixel_patrol.web.app import create_app
    except ImportError as e:
        raise typer.BadParameter(f"{e.name} missing; install with: pip install -e '.[web]'") from e

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # A server can't do the interactive device login, so prefer client credentials when available.
    # TODO: replace with per-user credentials entered in the UI.
    default_cred = Path("~/openeo.cred").expanduser()
    if credentials is None and not os.getenv("OPENEO_CREDENTIALS_FILE") and default_cred.exists():
        credentials = default_cred
    s = _settings(config, credentials)
    o = s.openeo
    auth = (f"client credentials ({o.credentials_file or 'env vars'})"
            if o.auth_method == "client_credentials" else "interactive OIDC (cached token from `pixel-patrol login`)")
    if not fake:
        console.print(f"openEO auth: [bold]{auth}[/bold]")
    if output:
        s.output_dir = output
    url = f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}/"
    console.print(f"pixel-patrol UI at [bold]{url}[/bold]" + (" [yellow](fake runner)[/yellow]" if fake else ""))
    if open_browser:
        import threading
        import webbrowser

        threading.Timer(1.0, webbrowser.open, (url,)).start()
    uvicorn.run(create_app(s, runner="fake" if fake else "pipeline", max_area_km2=max_area,
                           auth_label="none (fake runner)" if fake else auth),
                host=host, port=port, log_level="warning")


@app.command()
def fetch(
    geojson: Path = typer.Argument(..., exists=True),
    since: str = typer.Option("last month", "--since", "-s"),
    config: Path | None = typer.Option(None, "--config", "-c"),
    credentials: Path | None = typer.Option(None, "--credentials"),
    composite: bool = typer.Option(False, help="Median composite instead of full time series"),
):
    """Only download Sentinel-2 data (e.g. to build a training set)."""
    from pixel_patrol.data.aoi import load_aoi
    from pixel_patrol.data.openeo_client import Sentinel2Client
    from pixel_patrol.data.timeline import parse_lookback

    s = _settings(config, credentials)
    aoi, window = load_aoi(geojson), parse_lookback(since)
    client = Sentinel2Client(s.openeo)
    out = Path(s.output_dir) / aoi.name / "raw"
    fn = client.fetch_composite if composite else client.fetch_time_series
    ds = fn(aoi, window, s.bands, out)
    console.print(ds)


@app.command()
def login(config: Path | None = typer.Option(None, "--config", "-c"),
          credentials: Path | None = typer.Option(None, "--credentials")):
    """Authenticate with openEO once (token is cached) or test client credentials."""
    from pixel_patrol.data.openeo_client import Sentinel2Client

    conn = Sentinel2Client(_settings(config, credentials).openeo).connection
    console.print(f"Authenticated as: {conn.describe_account().get('user_id')}")


if __name__ == "__main__":
    app()
