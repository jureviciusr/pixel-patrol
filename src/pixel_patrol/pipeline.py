"""End-to-end: GeoJSON + lookback -> Sentinel-2 via openEO -> segmentation -> change summary."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import date as date_t
from datetime import timedelta
from pathlib import Path

import numpy as np

from pixel_patrol.analysis.change import compare
from pixel_patrol.analysis.summary import summarize
from pixel_patrol.config import Settings
from pixel_patrol.data.aoi import load_aoi
from pixel_patrol.data.openeo_client import Sentinel2Client
from pixel_patrol.data.stack import ImageStack
from pixel_patrol.data.timeline import TimeWindow, parse_lookback
from pixel_patrol.models import get_model

log = logging.getLogger(__name__)


def resolve_windows(window: TimeWindow, strategy: str) -> tuple[TimeWindow, TimeWindow]:
    if strategy == "year_over_year":
        return window.previous_year(), window
    if strategy == "split":
        return window.split()
    raise ValueError(f"Unknown comparison {strategy!r}")


def run(geojson: str | Path | dict, lookback: str, settings: Settings | None = None) -> dict:
    settings = settings or Settings.load()
    aoi = load_aoi(geojson)
    window = parse_lookback(lookback)
    out_dir = Path(settings.output_dir) / aoi.name
    raw_dir = out_dir / "raw"

    if settings.model.name == "tessera":  # embeddings are expensive on CPU; cache them
        settings.model.params.setdefault("cache_dir", str(out_dir / "cache"))
    model = get_model(settings.model)

    # Only download what the model needs (smaller, faster requests).
    bands = list(model.required_bands or settings.bands)
    strategy = settings.comparison
    if strategy == "auto":
        strategy = model.preferred_comparison
    w_before, w_after = resolve_windows(window, strategy)
    log.info("AOI %s (~%.1f km²), %s: %s..%s vs %s..%s", aoi.name, aoi.approx_area_km2, strategy,
             w_before.start, w_before.end, w_after.start, w_after.end)

    client = Sentinel2Client(settings.openeo)
    if strategy == "split":
        full = ImageStack.from_dataset(client.fetch_time_series(aoi, window, bands, raw_dir), bands)
        before, after = full.subset(w_before), full.subset(w_after)
    else:
        before = ImageStack.from_dataset(client.fetch_time_series(aoi, w_before, bands, raw_dir), bands)
        after = ImageStack.from_dataset(client.fetch_time_series(aoi, w_after, bands, raw_dir), bands)
        before = before.align_to(after)
    before, after = before.drop_empty(), after.drop_empty()
    if not len(before.dates) or not len(after.dates):
        raise RuntimeError(f"No clear acquisitions: before={len(before.dates)}, after={len(after.dates)}. "
                           "Use a longer lookback or raise max_cloud_cover.")
    log.info("Clear acquisitions: before=%d after=%d", len(before.dates), len(after.dates))

    seg_before, seg_after = model.segment_pair(before, after)
    report, changed = compare(model, seg_before, seg_after, pixel_area_ha=after.pixel_area_ha,
                              to_lonlat=after.pixel_to_lonlat)
    text = summarize(report, w_before, w_after, n_dates=(len(before.dates), len(after.dates)),
                     model=settings.model.name)

    np.save(out_dir / "mask_before.npy", seg_before.mask)
    np.save(out_dir / "mask_after.npy", seg_after.mask)
    np.save(out_dir / "changed.npy", changed)
    score = model.change_map(seg_before, seg_after)
    if score is not None:
        np.save(out_dir / "change_score.npy", score.astype(np.float32))
    _save_quicklook(out_dir, before, after, changed, score)

    result = {"aoi": aoi.name, "model": settings.model.name, "comparison": strategy,
              "before": [str(w_before.start), str(w_before.end)],
              "after": [str(w_after.start), str(w_after.end)],
              "dates_before": [str(d) for d in before.dates],
              "dates_after": [str(d) for d in after.dates],
              "classes": seg_before.classes, "report": asdict(report), "summary": text}
    (out_dir / "report.json").write_text(json.dumps(result, indent=2, default=str))
    (out_dir / "summary.txt").write_text(text)
    return result


def _save_quicklook(out_dir: Path, before: ImageStack, after: ImageStack, changed, score) -> None:
    """before RGB | after RGB | change overlay as PNG (needs matplotlib, optional)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    def rgb(stack):
        c = stack.composite()
        img = np.stack([c[stack.bands.index(b)] for b in ("B04", "B03", "B02")], -1)
        return np.clip(np.nan_to_num(img) / 3000, 0, 1)

    panels = [("before", rgb(before)), ("after", rgb(after))]
    fig, axes = plt.subplots(1, 3 + (score is not None), figsize=(6 * (3 + (score is not None)), 5))
    for ax, (t, im) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(t)
    over = panels[1][1].copy()
    over[changed] = [1, 0, 0]
    axes[2].imshow(over)
    axes[2].set_title("changed (red)")
    if score is not None:
        im = axes[3].imshow(score, cmap="magma", vmin=0, vmax=max(float(np.nanpercentile(score, 99.5)), 1e-3))
        axes[3].set_title("change score")
        fig.colorbar(im, ax=axes[3], fraction=0.03)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "quicklook.png", dpi=110)
    plt.close(fig)


# ====================================================================== patrol
# Object (aircraft) monitoring + optional "then vs now" comparison + HTML report.

PATROL_S2_BANDS = ["B04", "B02", "B03", "B08", "B8A", "B05", "B06", "B07", "B11", "B12"]


def resolve_reference(window: TimeWindow, reference: str | None) -> TimeWindow | None:
    """'2021' -> same calendar window in 2021; '1y' / 'last year' -> one year earlier;
    'YYYY-MM-DD..YYYY-MM-DD' -> explicit."""
    if not reference:
        return None
    ref = reference.strip().lower()
    if ref.isdigit() and len(ref) == 4:
        from dateutil.relativedelta import relativedelta

        return window.shift(relativedelta(years=window.end.year - int(ref)))
    if ref in ("1y", "last year", "year"):
        return window.previous_year()
    if ".." in ref:
        return parse_lookback(ref)
    raise ValueError(f"Can't parse reference {reference!r} (use a year like 2021, '1y' or a date range)")


def patrol(geojson: str | Path | dict, since: str = "last 3 months", reference: str | None = None,
           settings: Settings | None = None, use_s1: bool = True, use_s2: bool = True,
           land_change: bool = True, max_parallel: int = 3) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    from pixel_patrol import report as rep
    from pixel_patrol.analysis.objects import compare_periods, detect_objects, window_stats
    from pixel_patrol.analysis.summary import summarize_detections

    settings = settings or Settings.load()
    aoi = load_aoi(geojson)
    window = parse_lookback(since)
    ref_window = resolve_reference(window, reference)
    run_name = f"patrol_{window.start}_{window.end}" + (f"_vs_{ref_window.start.year}" if ref_window else "")
    out_dir = Path(settings.output_dir) / aoi.name / run_name
    raw_dir = Path(settings.output_dir) / aoi.name / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- downloads (parallel, one shared authenticated connection, retries on 429)
    client = Sentinel2Client(settings.openeo)
    jobs = {}
    periods = {"now": window, **({"ref": ref_window} if ref_window else {})}
    for key, w in periods.items():
        if use_s2:
            jobs[(key, "s2")] = (client.fetch_time_series, (aoi, w, PATROL_S2_BANDS, raw_dir))
        if use_s1:
            jobs[(key, "s1")] = (client.fetch_s1_time_series, (aoi, w, raw_dir))
    log.info("Fetching %d datasets for %s (%.1f km²)", len(jobs), aoi.name, aoi.approx_area_km2)
    _ = client.connection  # authenticate once before fanning out
    with ThreadPoolExecutor(max_parallel) as ex:
        futures = {k: ex.submit(fn, *args) for k, (fn, args) in jobs.items()}
        data = {k: f.result() for k, f in futures.items()}

    stacks: dict = {}
    for (key, sensor), ds in data.items():
        bands = PATROL_S2_BANDS if sensor == "s2" else ["VV", "VH"]
        st = ImageStack.from_dataset(ds, bands).subset(periods[key])
        stacks[(key, sensor)] = st.drop_empty() if sensor == "s2" else st
    if use_s1 and use_s2:  # put everything on the S2 grid of the current period
        grid = stacks[("now", "s2")]
        stacks = {k: (v.align_to(grid) if k != ("now", "s2") else v) for k, v in stacks.items()}

    # ---- object detection
    def det_for(key):
        return detect_objects(stacks.get((key, "s2")), stacks.get((key, "s1")))

    now_s2, now_s1 = stacks.get(("now", "s2")), stacks.get(("now", "s1"))
    det_now = det_for("now")
    months = [m for m in (1, 2, 3, 6, 12) if m <= max(1, round((window.end - window.start).days / 30))]
    windows = window_stats(det_now, window.end, months)

    det_ref = comparison = None
    if ref_window:
        det_ref = det_for("ref")
        comparison = compare_periods(det_ref, det_now)
    det_dict = det_now.to_dict()
    text = summarize_detections(det_dict, windows, window, comparison, ref_window)

    # ---- land-cover change vs reference (baseline or Tessera)
    lc_text, changed = None, None
    ref_s2 = stacks.get(("ref", "s2"))
    if ref_window and land_change and now_s2 is not None and ref_s2 is not None \
            and len(now_s2.dates) and len(ref_s2.dates):
        if settings.model.name == "tessera":
            settings.model.params.setdefault("cache_dir", str(raw_dir.parent / "cache"))
        model = get_model(settings.model)
        seg_b, seg_a = model.segment_pair(ref_s2, now_s2)
        lc, changed = compare(model, seg_b, seg_a, pixel_area_ha=now_s2.pixel_area_ha,
                              to_lonlat=now_s2.pixel_to_lonlat)
        lc_text = summarize(lc, ref_window, window, n_dates=(len(ref_s2.dates), len(now_s2.dates)),
                            model=settings.model.name)
        text += "\n\n" + lc_text

    result = {
        "aoi": aoi.name, "period": [str(window.start), str(window.end)],
        "reference": [str(ref_window.start), str(ref_window.end)] if ref_window else None,
        "summary": text, "land_change_summary": lc_text, "windows": windows,
        "detections": det_dict, "reference_detections": det_ref.to_dict() if det_ref else None,
        "comparison": comparison,
        "inputs": [f"{k[1].upper()} {periods[k[0]].start}..{periods[k[0]].end}: {len(v.dates)} dates"
                   for k, v in stacks.items()],
    }

    # ---- figures + report
    figs = {
        "overview": rep.fig_overview(now_s2, now_s1, det_now,
                                     f"{aoi.name}: objects on hard surfaces {window.start}..{window.end}"),
        "timeline": rep.fig_timeline(det_now, det_ref),
        "gallery": rep.fig_gallery(now_s2, now_s1, det_now),
    }
    if ref_window and now_s2 is not None and ref_s2 is not None and len(ref_s2.dates):
        figs["compare"] = rep.fig_period_compare(
            ref_s2, now_s2, det_ref, det_now, changed,
            (f"{ref_window.start}..{ref_window.end}", f"{window.start}..{window.end}"))
    for name, png in figs.items():
        if png:
            (out_dir / f"{name}.png").write_bytes(png)
    (out_dir / "summary.txt").write_text(text)
    result["report"] = str(rep.build_report(out_dir, result, figs))
    return result


# ====================================================================== multi-period site compare

def parse_period(spec: str) -> TimeWindow:
    """'2022-02' -> that calendar month; '2022' -> that year; or 'YYYY-MM-DD..YYYY-MM-DD'."""
    import calendar
    from datetime import date as _date

    s = spec.strip()
    if ".." in s:
        return parse_lookback(s)
    parts = s.split("-")
    if len(parts) == 2:
        y, m = int(parts[0]), int(parts[1])
        return TimeWindow(_date(y, m, 1), _date(y, m, calendar.monthrange(y, m)[1]))
    if len(parts) == 1 and len(s) == 4:
        return TimeWindow(_date(int(s), 1, 1), _date(int(s), 12, 31))
    raise ValueError(f"Can't parse period {spec!r} (use 2022-02, 2022 or a date range)")


def compare_site(geojson: str | Path | dict, periods: list[str], settings: Settings | None = None,
                 max_parallel: int = 3) -> dict:
    """Compare several periods of one site with S1 radar (+ clearest S2 scene per period)."""
    from concurrent.futures import ThreadPoolExecutor

    from pixel_patrol import report as rep
    from pixel_patrol.analysis import site

    settings = settings or Settings.load()
    aoi = load_aoi(geojson)
    wins = [parse_period(p) for p in periods]
    labels = [p if len(p) <= 7 else f"{w.start}..{w.end}" for p, w in zip(periods, wins)]
    out_dir = Path(settings.output_dir) / aoi.name / ("compare_" + "_".join(labels).replace("..", "-"))
    raw_dir = Path(settings.output_dir) / aoi.name / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optical: keep every scene + snow; we only want the clearest view per period.
    s2cfg = settings.openeo.model_copy(update={"max_cloud_cover": 100, "mask_snow": False})
    client, client2 = Sentinel2Client(settings.openeo), Sentinel2Client(s2cfg)
    _ = client.connection
    client2._conn = client._conn
    with ThreadPoolExecutor(max_parallel) as ex:
        f1 = [ex.submit(client.fetch_s1_time_series, aoi, w, raw_dir) for w in wins]
        f2 = [ex.submit(client2.fetch_time_series, aoi, w, PATROL_S2_BANDS, raw_dir) for w in wins]
        s1 = [ImageStack.from_dataset(f.result(), ["VV", "VH"]) for f in f1]
        s2 = [ImageStack.from_dataset(f.result(), PATROL_S2_BANDS) for f in f2]
    grid = s1[0]
    s1 = [s.align_to(grid) for s in s1]
    s2 = [s.align_to(grid) for s in s2]

    p = site.SiteParams()
    static = site.static_mask(s1, p)
    per = []
    for lab, w, a, b in zip(labels, wins, s1, s2):
        freq, per_pass = site.metal_frequency(a, static, p)
        pers = freq >= p.persist
        n_pers = int(ndimage_label(pers))
        t = site.best_optical(b)
        per.append({"period": lab, "start": str(w.start), "end": str(w.end),
                    "s1_passes": len(a.dates), "s1_dates": [str(d) for d in a.dates],
                    "metal_spots_per_pass": per_pass,
                    "metal_spots_mean": round(float(np.mean(per_pass)), 1) if per_pass else None,
                    "persistent_metal_spots": n_pers,
                    "persistent_metal_ha": round(float(pers.sum() * grid.pixel_area_ha), 2),
                    "optical_date": str(b.dates[t]) if t is not None else None,
                    "optical_clear": round(float(b.valid[t].mean()), 2) if t is not None else 0.0,
                    "_freq": freq, "_t": t})

    noise = [site.noise_floor_ha(a, p, grid.pixel_area_ha) for a in s1]
    known = [n for n in noise if n is not None]
    sig_ha = round(max([p.min_significant_ha, *(1.1 * n for n in known)]), 2)
    for x, n in zip(per, noise):
        x["noise_floor_ha"] = n

    def _change(a, b, la, lb):
        ch = site.backscatter_change(a, b, p)
        cl = [c for c in site.change_clusters(ch, grid.pixel_to_lonlat, p, grid.pixel_area_ha, top=10**6)
              if c["area_ha"] >= sig_ha]
        return {"from": la, "to": lb, "clusters": cl,
                "brighter_ha": round(sum(c["area_ha"] for c in cl if c["change"] == "brighter"), 2),
                "darker_ha": round(sum(c["area_ha"] for c in cl if c["change"] == "darker"), 2),
                "_map": ch}

    changes = [_change(s1[i - 1], s1[i], labels[i - 1], labels[i]) for i in range(1, len(s1))]
    if len(s1) > 2:  # first vs last as well
        changes.append(_change(s1[0], s1[-1], labels[0], labels[-1]))

    text = _site_summary(aoi.name, per, changes, sig_ha)
    figs = {
        "optical": rep.fig_site_optical(s2, per, labels),
        "radar": rep.fig_site_radar(s1, per, labels, static, p.persist),
        "change": rep.fig_site_change(s1[-1], changes),
    }
    clean = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
    result = {"aoi": aoi.name, "periods": [clean(x) for x in per],
              "changes": [clean(c) for c in changes], "summary": text,
              "static_structures_ha": round(float(static.sum() * grid.pixel_area_ha), 1),
              "significant_cluster_ha": sig_ha}
    for k, png in figs.items():
        if png:
            (out_dir / f"{k}.png").write_bytes(png)
    (out_dir / "summary.txt").write_text(text)
    result["report"] = str(rep.build_site_report(out_dir, result, figs))
    return result


def ndimage_label(mask) -> int:
    from scipy import ndimage

    return ndimage.label(mask, np.ones((3, 3)))[1]


def _site_summary(name: str, per: list[dict], changes: list[dict], sig_ha: float) -> str:
    lines = [f"Site comparison: {name}", ""]
    lines.append("Per period (Sentinel-1 radar; optical = clearest Sentinel-2 scene):")
    for x in per:
        opt = f"{x['optical_date']} ({x['optical_clear']:.0%} clear)" if x["optical_date"] else "none clear"
        lines.append(f"  {x['period']:<10} {x['s1_passes']:>2} passes | metal spots/pass {x['metal_spots_mean']} | "
                     f"parked most of period: {x['persistent_metal_spots']} spots "
                     f"({x['persistent_metal_ha']} ha) | optical {opt}")
    lines.append("")
    floors = ", ".join(f"{x['period']} {x['noise_floor_ha']} ha" for x in per if x.get("noise_floor_ha") is not None)
    lines.append("Radar backscatter change between periods (compact areas > 4 dB, "
                 "snow/moisture & field-scale effects removed).")
    lines.append(f"Noise floor (largest chance cluster within one period, odd vs even passes): {floors}.")
    lines.append(f"Only clusters >= {sig_ha} ha are reported as significant.")
    for c in changes:
        lines.append(f"  {c['from']} -> {c['to']}: {len(c['clusters'])} significant clusters "
                     f"(brighter {c['brighter_ha']} ha, darker {c['darker_ha']} ha)")
        for k in c["clusters"][:5]:
            lines.append(f"      {k['change']:<8} {k['area_ha']:5.2f} ha at {k['lat']:.5f}N {k['lon']:.5f}E "
                         f"(VV {k['dVV_db']:+.1f} dB, VH {k['dVH_db']:+.1f} dB)")
    return "\n".join(lines)


# ====================================================================== monthly build-up

def quarters_covering(start: date_t, end: date_t) -> list[TimeWindow]:
    out = []
    y, q = start.year, (start.month - 1) // 3
    while True:
        a = date_t(y, 3 * q + 1, 1)
        if a > end:
            break
        b = (date_t(y + (q == 3), 1 if q == 3 else 3 * q + 4, 1)) - timedelta(days=1)
        out.append(TimeWindow(a, b))
        q += 1
        if q == 4:
            y, q = y + 1, 0
    return out


def buildup(geojson: str | Path | dict, start: str, end: str, settings: Settings | None = None,
            max_parallel: int = 3, baseline: str = "previous_month", context_m: float = 300.0,
            fallback: bool = True) -> dict:
    """Month-by-month: SAR new metal/structures vs. a baseline month, EO confirmation.

    baseline: previous_month (month after month), first_month (vs. the start month) or
    previous_year (vs. the same month a year earlier).
    context_m: data is downloaded for the AOI grown by this much, because the radar filters need
    surroundings; change is only reported inside the AOI itself.
    fallback: if nothing is found, rescan with high sensitivity (see analyse_with_fallback).
    """
    from concurrent.futures import ThreadPoolExecutor

    from pixel_patrol import report as rep
    from pixel_patrol.analysis import buildup as bu

    settings = settings or Settings.load()
    aoi = load_aoi(geojson)
    months = bu.month_windows(start, end)
    bu.reference_windows(months, baseline)  # validate early
    if baseline != "previous_year" and len(months) < 2:
        raise ValueError("A monthly baseline needs at least two months (the first is the baseline)")
    quarters = quarters_covering(bu.data_start(months, baseline), months[-1].end)
    fetch_aoi = aoi.buffered(context_m) if context_m > 0 else aoi
    suffix = "" if baseline == "previous_year" else f"_{baseline}"
    out_dir = Path(settings.output_dir) / aoi.name / f"buildup_{start}_{end}{suffix}"
    raw_dir = Path(settings.output_dir) / aoi.name / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    s2cfg = settings.openeo.model_copy(update={"max_cloud_cover": 100, "mask_snow": False})
    c1, c2 = Sentinel2Client(settings.openeo), Sentinel2Client(s2cfg)
    _ = c1.connection
    c2._conn = c1._conn
    log.info("Fetching %d quarters of S1 + S2 for %s", len(quarters), aoi.name)
    with ThreadPoolExecutor(max_parallel) as ex:
        f1 = [ex.submit(c1.fetch_s1_time_series, fetch_aoi, q, raw_dir) for q in quarters]
        f2 = [ex.submit(c2.fetch_time_series, fetch_aoi, q, PATROL_S2_BANDS, raw_dir) for q in quarters]
        s1 = ImageStack.concat([ImageStack.from_dataset(f.result(), ["VV", "VH"]) for f in f1])
        s2 = ImageStack.concat([ImageStack.from_dataset(f.result(), PATROL_S2_BANDS) for f in f2])
    s2 = s2.align_to(s1)

    region = aoi.raster_mask(s1.x, s1.y, s1.crs)
    log.info("AOI covers %d px (%.1f ha) of a %dx%d context grid", region.sum(),
             region.sum() * s1.pixel_area_ha, *region.shape)
    res, scans = bu.analyse_with_fallback(s1, s2, months, s1.pixel_to_lonlat, baseline=baseline,
                                          region=region, fallback=fallback)
    for sc in scans:
        log.info("Scan %s sensitivity, %s: %s", sc["sensitivity"], sc["baseline"], sc["headline"])

    # base map: clearest snow-free-ish scene of the study period
    summer = [i for i, d in enumerate(s2.dates) if months[0].start <= d <= months[-1].end and 5 <= d.month <= 9
              and s2.valid[i][region].mean() > 0.5]
    cand = summer or [i for i, d in enumerate(s2.dates) if months[0].start <= d <= months[-1].end]
    t = max(cand, key=lambda i: s2.valid[i][region].mean())
    base = rep._stretch(np.stack([s2.data[t][..., s2.bands.index(b)] for b in ("B04", "B03", "B02")], -1))
    figs = {
        "locator": rep.fig_locator(aoi.geometry.bounds),
        "chart": rep.fig_buildup_chart(res),
        "map": rep.fig_zone_map(base, res, f"Zones with new radar-bright areas (base image {s2.dates[t]})"),
        "table": rep.fig_zone_table(res) if res.zone_rows else None,
    }
    top = (sorted([r for r in res.zone_rows if r["kind"] == "more"], key=lambda r: -r["area_ha"] * r["months_active"])[:6]
           + sorted([r for r in res.zone_rows if r["kind"] == "less"], key=lambda r: -r["area_ha"] * r["months_active"])[:4])
    strips = {r["zone"]: rep.fig_zone_strip(res, r, s1, s2) for r in top}
    for k, png in figs.items():
        if png:
            (out_dir / f"{k}.png").write_bytes(png)
    meta = {"title": f"Build-up check: {aoi.name}",
            "subtitle": f"{months[0].start:%B %Y} – {months[-1].start:%B %Y}, "
                        + (f"each month vs. {bu.BASELINES[res.baseline]}" if res.baseline != "first_month"
                           else f"each month vs. {months[0].start:%B %Y}")
                        + (" (high-sensitivity rescan)" if res.verdict.get("fallback") else ""),
            "baseline": res.baseline, "scans": scans,
            "inputs": [f"Sentinel-1: {len(s1.dates)} passes {s1.dates[0]}..{s1.dates[-1]}",
                       f"Sentinel-2: {len(s2.dates)} scenes {s2.dates[0]}..{s2.dates[-1]}"]}
    report = rep.build_buildup_report(out_dir, meta, res, figs, strips)
    summary = res.verdict["headline"] + "\n" + "\n".join(" - " + x for x in res.verdict["lines"])
    (out_dir / "summary.txt").write_text(summary)
    out = {"aoi": aoi.name, "baseline": baseline, "baseline_used": res.baseline, "scans": scans,
           "verdict": res.verdict,
           "zones": [{k: v for k, v in r.items() if not k.startswith("_")} for r in res.zone_rows],
           "months": [{"month": m.start.strftime("%Y-%m"),
                       **{k: v for k, v in s.items() if k in ("new_ha", "removed_ha", "threshold_ha", "passes", "baseline")}}
                      for m, s in zip(months, res.sar)],
           "cells": {f"{z}:{months[i].start:%Y-%m}": c for (z, i), c in res.cells.items()},
           "summary": summary, "report": str(report)}
    (out_dir / "result.json").write_text(json.dumps(out, indent=2, default=str))
    return out
