"""Command-line interface."""

from __future__ import annotations

import logging
from pathlib import Path

import typer
from rich.console import Console

from pixel_patrol.config import Settings

app = typer.Typer(help="Sentinel-2 change detection for a GeoJSON area.", no_args_is_help=True)
console = Console()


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
    verbose: bool = typer.Option(False, "-v"),
):
    """Fetch imagery, segment, and summarize what changed."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING)
    from pixel_patrol.pipeline import run

    s = Settings.load(config)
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
    console.print(result["summary"])
    console.print(f"\n[dim]Saved to {s.output_dir}/{result['aoi']}/[/dim]")


@app.command()
def fetch(
    geojson: Path = typer.Argument(..., exists=True),
    since: str = typer.Option("last month", "--since", "-s"),
    config: Path | None = typer.Option(None, "--config", "-c"),
    composite: bool = typer.Option(False, help="Median composite instead of full time series"),
):
    """Only download Sentinel-2 data (e.g. to build a training set)."""
    from pixel_patrol.data.aoi import load_aoi
    from pixel_patrol.data.openeo_client import Sentinel2Client
    from pixel_patrol.data.timeline import parse_lookback

    s = Settings.load(config)
    aoi, window = load_aoi(geojson), parse_lookback(since)
    client = Sentinel2Client(s.openeo)
    out = Path(s.output_dir) / aoi.name / "raw"
    fn = client.fetch_composite if composite else client.fetch_time_series
    ds = fn(aoi, window, s.bands, out)
    console.print(ds)


@app.command()
def login(config: Path | None = typer.Option(None, "--config", "-c")):
    """Authenticate with openEO once (token is cached)."""
    from pixel_patrol.data.openeo_client import Sentinel2Client

    conn = Sentinel2Client(Settings.load(config).openeo).connection
    console.print(f"Authenticated as: {conn.describe_account().get('user_id')}")


if __name__ == "__main__":
    app()
