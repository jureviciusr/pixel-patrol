"""Figures + a self-contained HTML report (images embedded, opens offline)."""

from __future__ import annotations

import base64
import html
import io
import json
from datetime import date
from pathlib import Path

import numpy as np

from pixel_patrol.analysis.objects import DetectionResult
from pixel_patrol.data.stack import ImageStack

KIND_COLORS = {"long-term": "#ff3b30", "intermittent": "#ffcc00"}

# Dark theme shared by the HTML and the matplotlib figures.
BG, CARD, FG, MUTED, LINE = "#0f1115", "#181b22", "#e6e6e6", "#9aa0a6", "#2e333d"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("dark_background")
    plt.rcParams.update({
        "figure.facecolor": CARD, "axes.facecolor": CARD, "savefig.facecolor": CARD,
        "axes.edgecolor": MUTED, "axes.labelcolor": FG, "text.color": FG,
        "xtick.color": FG, "ytick.color": FG, "grid.color": LINE,
        "legend.facecolor": BG, "legend.edgecolor": LINE,
    })
    return plt


def rgb(stack: ImageStack, t: int | None = None, gain: float = 2500) -> np.ndarray:
    c = stack.composite() if t is None else np.moveaxis(stack.data[t], -1, 0)
    img = np.stack([c[stack.bands.index(b)] for b in ("B04", "B03", "B02")], -1)
    return np.clip(np.nan_to_num(img) / gain, 0, 1) ** 0.9


def _fig_to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    _plt().close(fig)
    return buf.getvalue()


def _apron_box(apron: np.ndarray, pad: int = 8):
    rr, cc = np.nonzero(apron)
    if not len(rr):
        return slice(None), slice(None)
    h, w = apron.shape
    return (slice(max(rr.min() - pad, 0), min(rr.max() + pad, h)),
            slice(max(cc.min() - pad, 0), min(cc.max() + pad, w)))


# ---------------------------------------------------------------- figures
def fig_overview(s2: ImageStack | None, s1: ImageStack | None, det: DetectionResult,
                 title: str, label_top: int = 15) -> bytes:
    plt = _plt()
    if s2 is not None and len(s2.dates):
        base = rgb(s2)
    else:
        vv = 10 * np.log10(np.nanmedian(s1.data[..., s1.bands.index("VV")], 0))
        base = np.clip((vv + 25) / 30, 0, 1)
    fig, ax = plt.subplots(figsize=(14, 7.5))
    ax.imshow(base, cmap="gray")
    ax.contour(det.apron, [0.5], colors="cyan", linewidths=0.6)
    for i, sp in enumerate(det.spots):
        ax.scatter(sp["col"], sp["row"], s=20 + 220 * sp["occupancy"], facecolors="none",
                   edgecolors=KIND_COLORS[sp["kind"]], linewidths=1.4)
        if i < label_top:
            ax.annotate(str(sp["id"]), (sp["col"], sp["row"]), xytext=(4, -4),
                        textcoords="offset points", color="white", fontsize=7)
    ax.set_title(title)
    ax.axis("off")
    from matplotlib.lines import Line2D

    ax.legend(handles=[
        Line2D([], [], color="cyan", label="hard surface (apron/taxiway/runway)"),
        Line2D([], [], marker="o", ls="", mfc="none", mec=KIND_COLORS["long-term"],
               label="object on most dates"),
        Line2D([], [], marker="o", ls="", mfc="none", mec=KIND_COLORS["intermittent"],
               label="object on some dates (circle size = occupancy)"),
    ], loc="lower left", fontsize=8, framealpha=0.7)
    return _fig_to_png(fig)


def fig_timeline(det: DetectionResult, ref: DetectionResult | None = None) -> bytes:
    plt = _plt()
    import matplotlib.dates as mdates

    fig, axes = plt.subplots(1, 2 if ref else 1, figsize=(14 if ref else 11, 3.6), squeeze=False)
    for ax, r, name in zip(axes[0], [det, ref] if ref else [det], ["current", "reference"]):
        pd = r.per_date()
        for sensor, style in (("S1", {"color": "#1f77b4", "marker": ".", "lw": 1}),
                              ("S2", {"color": "#2ca02c", "marker": "s", "lw": 0, "ms": 6})):
            if pd[sensor]:
                xs = [date.fromisoformat(d) for d in pd[sensor]]
                ax.plot(xs, list(pd[sensor].values()), label=f"{sensor} ({'radar' if sensor == 'S1' else 'optical'})", **style)
        if len(pd["S1"]) >= 6:
            # Each S1 track sees aircraft differently; a 6-day window = one full track cycle.
            xs = [date.fromisoformat(d) for d in pd["S1"]]
            ys = np.array(list(pd["S1"].values()), float)
            roll = [ys[[abs((x - y).days) <= 3 for y in xs]].mean() for x in xs]
            ax.plot(xs, roll, color="#d62728", lw=2.2, label="S1 6-day mean")
        for d in r.noisy_dates.get("S1", []):
            ax.axvline(date.fromisoformat(d), color="grey", ls=":", lw=0.8)
        ax.set_ylabel("objects detected")
        ax.set_title(f"Objects per acquisition ({name})")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return _fig_to_png(fig)


def fig_gallery(s2: ImageStack | None, s1: ImageStack | None, det: DetectionResult,
                n: int = 4) -> bytes | None:
    """Most recent acquisitions, cropped to the airfield, with detections boxed."""
    plt = _plt()
    from matplotlib.patches import Rectangle

    panels = []
    sl = _apron_box(det.apron)
    if s1 is not None:
        s1a = s1.align_to(s2) if s2 is not None else s1
        used = [d for d in s1a.dates if d in set(det.s1_dates)][-n:]
        for d in used:
            t = s1a.dates.index(d)
            vv = 10 * np.log10(np.clip(s1a.data[t][..., s1a.bands.index("VV")], 1e-5, None))
            panels.append(("S1", d, np.clip((vv + 25) / 30, 0, 1)))
    if s2 is not None:
        for d in det.s2_dates[-n:]:
            panels.append(("S2", d, rgb(s2, s2.dates.index(d))))
    if not panels:
        return None
    cols = 2
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 2.6 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (sensor, d, img) in zip(axes.ravel(), panels):
        ax.imshow(img[sl], cmap="gray" if img.ndim == 2 else None)
        found = [x for x in det.detections if x.sensor == sensor and x.date == d]
        for x in found:
            r0, c0, r1, c1 = x.bbox
            ax.add_patch(Rectangle((c0 - sl[1].start - 0.5, r0 - sl[0].start - 0.5), c1 - c0, r1 - r0,
                                   fill=False, ec="red" if sensor == "S1" else "magenta", lw=1.1))
        ax.set_title(f"{sensor} {d}: {len(found)} objects", fontsize=9)
    fig.tight_layout()
    return _fig_to_png(fig)


def fig_period_compare(ref_s2: ImageStack, now_s2: ImageStack, ref_det: DetectionResult | None,
                       now_det: DetectionResult | None, changed: np.ndarray | None,
                       labels: tuple[str, str]) -> bytes:
    plt = _plt()
    n = 3 if changed is not None else 2
    fig, axes = plt.subplots(n, 1, figsize=(14, 7 * n))
    for ax, s, det, lab in zip(axes, [ref_s2, now_s2], [ref_det, now_det], labels):
        ax.imshow(rgb(s))
        if det is not None:
            for sp in det.spots:
                ax.scatter(sp["col"], sp["row"], s=20 + 200 * sp["occupancy"], facecolors="none",
                           edgecolors=KIND_COLORS[sp["kind"]], linewidths=1.2)
        ax.set_title(lab)
        ax.axis("off")
    if changed is not None:
        over = rgb(now_s2).copy()
        over[changed] = [1, 0, 0]
        axes[2].imshow(over)
        axes[2].set_title("land-cover change (red)")
        axes[2].axis("off")
    fig.tight_layout()
    return _fig_to_png(fig)


# ---------------------------------------------------------------- HTML
_CSS = """
:root{color-scheme:dark}
body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:1200px;margin:2em auto;
padding:0 1em;color:#e6e6e6;background:#0f1115}
h1{margin-bottom:.1em} .sub{color:#9aa0a6;margin-top:0} img{max-width:100%;border:1px solid #2e333d;
border-radius:4px;background:#181b22} pre{background:#181b22;border:1px solid #2e333d;padding:1em;
border-radius:4px;white-space:pre-wrap} table{border-collapse:collapse;font-size:.85em;background:#181b22}
td,th{border:1px solid #2e333d;padding:3px 8px;text-align:right} th{background:#22262f}
.card{background:#181b22;border:1px solid #2e333d;border-radius:6px;padding:1em;margin:1em 0}
.kpi{display:inline-block;margin-right:2.5em} .kpi b{font-size:1.8em;display:block}
.note{color:#80868b;font-size:.85em} a{color:#8ab4f8} a:visited{color:#c58af9}
@page{size:A4;margin:0}
@media print{html,body{background:#0f1115}
*{-webkit-print-color-adjust:exact;print-color-adjust:exact}
body{max-width:none;margin:0;padding:12mm 12mm} h1,h2,h3{break-after:avoid}
img,.kpi,.verdict,table,pre{break-inside:avoid} a{text-decoration:none}
img{max-height:130mm;width:auto;max-width:100%;display:block;margin:0 auto .4em}
.card{padding:.6em 1em;margin:.6em 0} .zone{margin:.8em 0}}
"""


def _img(png: bytes | None) -> str:
    if not png:
        return ""
    return f'<img src="data:image/png;base64,{base64.b64encode(png).decode()}">'


def _table(rows: list[dict], cols: list[str]) -> str:
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(r.get(c, '')))}</td>" for c in cols) + "</tr>"
                   for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def write_html(out: Path, title: str, subtitle: str, kpis: list[tuple[str, str]],
               sections: list[tuple[str, str]]) -> Path:
    k = "".join(f'<div class="kpi"><b>{html.escape(v)}</b>{html.escape(n)}</div>' for n, v in kpis)
    body = "".join(f'<div class="card"><h2>{html.escape(h)}</h2>{c}</div>' for h, c in sections)
    out.write_text(f"""<!doctype html><html><head><meta charset="utf-8">
<title>{html.escape(title)}</title><style>{_CSS}</style></head><body>
<h1>{html.escape(title)}</h1><p class="sub">{html.escape(subtitle)}</p>
<div class="card">{k}</div>{body}
<p class="note">Generated by pixel-patrol. Sentinel-1/2 data: Copernicus Data Space Ecosystem via openEO.
10 m pixels: objects are "something large (aircraft-sized) is here", not identifications.</p>
</body></html>""")
    return out


def build_report(out_dir: Path, result: dict, figures: dict[str, bytes | None]) -> Path:
    det = result["detections"]
    spots = det["spots"]
    win = result.get("windows", [])
    kpis = [
        ("parking positions with objects", str(len(spots))),
        ("objects on most dates", str(sum(1 for s in spots if s["kind"] == "long-term"))),
        ("radar dates", str(len(det["s1_dates"]))),
        ("clear optical dates", str(len(det["s2_dates"]))),
    ]
    if win:
        last = win[0]
        if last.get("S1_mean") is not None:
            kpis.insert(0, (f"objects per radar pass ({last['window']})", str(last["S1_mean"])))
    sections = [
        ("Summary", f"<pre>{html.escape(result['summary'])}</pre>"),
        ("Where objects are parked", _img(figures.get("overview"))),
        ("Activity over time", _img(figures.get("timeline"))
         + (_table(win, ["window", "start", "S1_dates", "S1_mean", "S1_max", "S2_dates", "S2_mean",
                         "S2_max", "spots_used"]) if win else "")),
        ("Latest acquisitions", _img(figures.get("gallery"))),
    ]
    if figures.get("compare"):
        sections.append(("Then vs now", _img(figures["compare"])
                         + (f"<pre>{html.escape(result.get('land_change_summary', ''))}</pre>"
                            if result.get("land_change_summary") else "")))
    sections.append(("Parking positions", _table(
        [{**s, "lat": s.get("lat"), "lon": s.get("lon"), "sensors": "+".join(s["sensors"])}
         for s in spots[:60]],
        ["id", "kind", "occupancy", "n_dates", "first", "last", "sensors", "confirmed",
         "length_m", "lat", "lon"])))
    sections.append(("Raw data", (f'<p class="note">Full results: <code>result.json</code>. Inputs: '
                     f'{html.escape(", ".join(result.get("inputs", [])))}</p>')))
    p = result["period"]
    out = write_html(out_dir / "report.html", f"pixel-patrol: {result['aoi']}",
                     f"{p[0]} → {p[1]}" + (f"  (reference {result['reference'][0]} → "
                                           f"{result['reference'][1]})" if result.get("reference") else ""),
                     kpis, sections)
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))
    return out


# ---------------------------------------------------------------- site comparison
# ---------------------------------------------------------------- locator map
_BASEMAP = Path(__file__).parent / "data" / "basemap"


def _km(lon1, lat1, lon2, lat2) -> float:
    import math

    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * math.asin(math.sqrt(a))


def _bearing(lon1, lat1, lon2, lat2) -> str:
    import math

    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    b = math.degrees(math.atan2(math.sin(dl) * math.cos(p2),
                                math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)))
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][round((b % 360) / 45) % 8]


def fig_locator(bounds: tuple[float, float, float, float]) -> bytes | None:
    """Where on Earth is the AOI? Continent view boxing a regional view, AOI starred.

    bounds: (west, south, east, north) in degrees. Uses bundled Natural Earth data (offline).
    """
    try:
        import geopandas as gpd
    except ImportError:
        return None
    import math

    from matplotlib.patches import Rectangle

    plt = _plt()
    w, s, e, n = bounds
    lon, lat = (w + e) / 2, (s + n) / 2
    countries = gpd.read_file(_BASEMAP / "countries.geojson")
    places = json.loads((_BASEMAP / "places.json").read_text())
    home = countries[countries.contains(gpd.points_from_xy([lon], [lat])[0])]
    home_name = home.iloc[0]["name"] if len(home) else None

    near = sorted(places, key=lambda p: _km(lon, lat, p["lon"], p["lat"]))
    big = [p for p in near if p["pop"] >= 300_000][:1]
    refs = []
    for p in near[:1] + big:
        if p not in refs:
            refs.append(p)
    ref_txt = "; ".join(f"{_km(p['lon'], p['lat'], lon, lat):.0f} km {_bearing(p['lon'], p['lat'], lon, lat)} of "
                        f"{p['name']}" for p in refs)

    # (half-width lon, half-height lat) per panel
    spans = [(40, 22), (6, 3.5)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for k, (ax, (dx, dy)) in enumerate(zip(axes, spans)):
        x0, x1 = lon - dx, lon + dx
        y0, y1 = max(lat - dy, -85), min(lat + dy, 85)
        # label area: keep text away from the frame so it is not cut off
        lx0, lx1, ly0, ly1 = x0 + 0.2 * dx, x1 - 0.2 * dx, y0 + 0.05 * dy, y1 - 0.08 * dy
        ax.set_facecolor("#0d2235")  # sea
        countries.plot(ax=ax, color="#2b313c", edgecolor="#6b7280", linewidth=0.5 if k == 0 else 0.8)
        if home_name:
            home.plot(ax=ax, color="#3a4252", edgecolor="#9aa0a6", linewidth=1.0)
        # cities: few on the continent view, more when zoomed in. Labels go right, or left near the
        # right frame edge; a label is skipped if it would sit on top of one already placed.
        inview = [p for p in places if x0 + 0.03 * dx < p["lon"] < x1 - 0.03 * dx and ly0 < p["lat"] < ly1]
        if k == 0:
            pick = [p for p in inview if (p["capital"] and p["pop"] >= 2_000_000) or p["pop"] >= 8_000_000]
        else:
            pick = sorted(inview, key=lambda p: -p["pop"])[:16]
        placed: list[tuple[float, float, float, float]] = []  # label boxes (x0, x1, y0, y1)
        cw, lh = 0.027 * dx, 0.075 * dy  # approx. char width / line height in degrees

        def _free(box, placed=placed):
            return not any(box[0] < q[1] and q[0] < box[1] and box[2] < q[3] and q[2] < box[3] for q in placed)

        for p in sorted(pick, key=lambda p: -p["pop"]):
            wl = (len(p["name"]) + 1) * cw
            pref_left = p["lon"] > x1 - 0.4 * dx or (
                lon - 0.35 * dx < p["lon"] < lon and abs(p["lat"] - lat) < 0.1 * dy)  # keep off the star
            for left in (pref_left, not pref_left):
                box = ((p["lon"] - wl, p["lon"]) if left else (p["lon"], p["lon"] + wl)) + (p["lat"], p["lat"] + lh)
                if _free(box) and (not left or box[0] > x0) and (left or box[1] < x1):
                    break
            else:
                continue
            placed.append(box)
            ax.plot(p["lon"], p["lat"], "o", ms=3 if k == 0 else 4, color="#e6e6e6", zorder=3)
            ax.text(p["lon"], p["lat"], f"{p['name']} " if left else f" {p['name']}",
                    ha="right" if left else "left", fontsize=7.5 if k == 0 else 8.5, color=FG,
                    va="bottom", zorder=3, clip_on=True)
        # country labels where they do not collide with a city label
        for _, c in countries.sort_values("rank").iterrows():
            if lx0 < c["lx"] < lx1 and ly0 < c["ly"] < ly1 and (k == 1 or c["rank"] <= 2):
                hw = len(c["name"]) * cw * 0.5
                box = (c["lx"] - hw, c["lx"] + hw, c["ly"] - lh / 2, c["ly"] + lh / 2)
                if _free(box):
                    placed.append(box)
                    ax.text(c["lx"], c["ly"], c["name"], fontsize=8 if k == 0 else 9, color="#c9ccd1",
                            ha="center", va="center", alpha=0.85, style="italic", clip_on=True)
        # AOI / next panel's extent
        if k == 0:
            ndx, ndy = spans[1]
            ax.add_patch(Rectangle((lon - ndx, lat - ndy), 2 * ndx, 2 * ndy, fill=False, ec="#ffcc00",
                                   lw=1.2, zorder=4))
        ax.plot(lon, lat, marker="*", ms=14, color="#ff3b30", mec="white", mew=0.8,
                zorder=5)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect(1 / math.cos(math.radians(lat)))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        width_km = 2 * dx * 111.32 * math.cos(math.radians(lat))
        ax.set_title(f"~{width_km:,.0f} km across", fontsize=10, color=MUTED)
    where = f"{lat:.4f}N {lon:.4f}E" + (f", {home_name}" if home_name else "")
    fig.suptitle(f"Location: {where}  ({ref_txt})", fontsize=12)
    fig.tight_layout()
    return _fig_to_png(fig)


def _stretch(img):
    lo, hi = np.nanpercentile(img, 1), np.nanpercentile(img, 99.5)
    return np.clip(np.nan_to_num((img - lo) / max(hi - lo, 1e-6)), 0, 1)


def fig_site_optical(s2s, per, labels) -> bytes | None:
    plt = _plt()
    if all(x["_t"] is None for x in per):
        return None
    fig, axes = plt.subplots(1, len(s2s), figsize=(7 * len(s2s), 7), squeeze=False)
    for ax, s, x, lab in zip(axes[0], s2s, per, labels):
        ax.axis("off")
        if x["_t"] is None:
            ax.set_title(f"{lab}: no clear optical scene")
            continue
        img = np.stack([s.data[x["_t"]][..., s.bands.index(b)] for b in ("B04", "B03", "B02")], -1)
        ax.imshow(_stretch(img))
        ax.set_title(f"{lab}: Sentinel-2 {x['optical_date']} ({x['optical_clear']:.0%} clear)")
    fig.tight_layout()
    return _fig_to_png(fig)


def fig_site_radar(s1s, per, labels, static, persist) -> bytes:
    plt = _plt()
    fig, axes = plt.subplots(1, len(s1s), figsize=(7 * len(s1s), 7), squeeze=False)
    for ax, s, x, lab in zip(axes[0], s1s, per, labels):
        import warnings

        with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            vv = 10 * np.log10(np.nanmedian(s.data[..., s.bands.index("VV")], 0))
        ax.imshow(vv, cmap="gray", vmin=-25, vmax=5)
        ax.contour(static, [0.5], colors="cyan", linewidths=0.4)
        ax.imshow(np.ma.masked_less(x["_freq"], persist), cmap="autumn", vmin=persist, vmax=1)
        ax.set_title(f"{lab}: radar VV median, {x['s1_passes']} passes\n"
                     f"orange = metal on >= {persist:.0%} of passes, cyan = fixed structures")
        ax.axis("off")
    fig.tight_layout()
    return _fig_to_png(fig)


def fig_site_change(base, changes) -> bytes:
    plt = _plt()
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(2, len(changes), figsize=(7 * len(changes), 13), squeeze=False)
    for j, c in enumerate(changes):
        for i, band in enumerate(("VV", "VH")):
            ax = axes[i, j]
            im = ax.imshow(c["_map"][band], cmap="RdBu_r", vmin=-6, vmax=6)
            for k in c["clusters"][:15]:
                r0, c0, r1, c1 = k["bbox"]
                ax.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0, fill=False,
                                       ec="black", lw=1))
            ax.set_title(f"{band}: {c['to']} vs {c['from']} (dB)")
            ax.axis("off")
    fig.colorbar(im, ax=axes, fraction=0.015, label="red = brighter (new objects/material), blue = darker")
    return _fig_to_png(fig)


def build_site_report(out_dir: Path, result: dict, figures: dict) -> Path:
    per = result["periods"]
    kpis = [(f"{x['period']} metal parked", f"{x['persistent_metal_spots']}") for x in per]
    for c in result["changes"]:
        kpis.append((f"{c['from']}→{c['to']} brighter / darker ha", f"{c['brighter_ha']} / {c['darker_ha']}"))
    rows = []
    for c in result["changes"]:
        for k in c["clusters"]:
            rows.append({"compare": f"{c['from']}→{c['to']}", **k})
    sections = [
        ("Summary", f"<pre>{html.escape(result['summary'])}</pre>"),
        ("Optical (clearest scene per period)", _img(figures.get("optical")) or "<p>No clear scene.</p>"),
        ("Radar: metal parked most of the period", _img(figures.get("radar"))),
        ("Radar: what changed between periods", _img(figures.get("change"))),
        ("Change clusters", _table(rows, ["compare", "change", "area_ha", "dVV_db", "dVH_db", "lat", "lon"])),
        ("Per-pass data", _table([{k: v for k, v in x.items() if k != "s1_dates"} for x in per],
                                 ["period", "s1_passes", "metal_spots_per_pass", "metal_spots_mean",
                                  "persistent_metal_spots", "persistent_metal_ha", "optical_date",
                                  "optical_clear"])),
    ]
    out = write_html(out_dir / "report.html", f"pixel-patrol site comparison: {result['aoi']}",
                     " vs ".join(x["period"] for x in per), kpis, sections)
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))
    return out


# ================================================================ build-up report (human-first)
def _mlabel(w) -> str:
    return w.start.strftime("%b\n%Y") if w.start.month == 1 or w is None else w.start.strftime("%b")


def _vs(res) -> str:
    from pixel_patrol.analysis.buildup import BASELINES

    b = getattr(res, "baseline", "previous_year")
    return f"{res.months[0].start:%b %Y}" if b == "first_month" else BASELINES[b]


def fig_buildup_chart(res) -> bytes:
    plt = _plt()
    months = res.months
    x = np.arange(len(months))
    new = [s.get("new_ha") or 0 for s in res.sar]
    rem = [-(s.get("removed_ha") or 0) for s in res.sar]
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.bar(x, new, color="#d62728", label="new radar-bright area (metal / structures)")
    ax.bar(x, rem, color="#1f77b4", alpha=0.6, label="radar-bright area that disappeared")
    for i, v in enumerate(new):
        if v:
            ax.text(i, v + 0.2, f"{v:.1f}", ha="center", fontsize=10, fontweight="bold")
    for i, s in enumerate(res.sar):
        if s.get("missing"):
            ax.text(i, 0.3, "baseline" if s.get("baseline") else "no data", ha="center", rotation=90,
                    color="grey", fontsize=9)
    ax.axhline(0, color=FG, lw=0.8)
    ax.margins(y=0.12)
    ax.set_xticks(x, [m.start.strftime("%b %Y" if (i == 0 or m.start.month == 1) else "%b")
                      for i, m in enumerate(months)], fontsize=10)
    ax.set_ylabel(f"hectares (vs. {_vs(res)})", fontsize=10)
    ax.set_title("How much new metal / structure-like radar return is there each month?", fontsize=13)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return _fig_to_png(fig)


def _zone_colors(n):
    import matplotlib

    cmap = matplotlib.colormaps["tab10"]
    return [cmap(i % 10) for i in range(n)]


def fig_zone_map(base_rgb: np.ndarray, res, title: str) -> bytes:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(base_rgb)
    region = getattr(res, "region", None)
    if region is not None and not region.all():
        ax.contour(region, [0.5], colors=["white"], linewidths=1.5, linestyles="dashed")
    cols = _zone_colors(len(res.zone_rows))
    for r, col in zip(res.zone_rows, cols):
        zm = res.zones == r["zone"]
        ax.contour(zm, [0.5], colors=[col], linewidths=2.2)
        r0, _c0, _r1, c1 = r["bbox"]
        ax.text(c1 + 1, r0, str(r["zone"]), color="black", fontsize=13, fontweight="bold",
                bbox={"facecolor": col, "alpha": 0.9, "boxstyle": "round,pad=0.2"})
    ax.set_title(title, fontsize=13)
    ax.axis("off")
    fig.tight_layout()
    return _fig_to_png(fig)


def fig_zone_table(res) -> bytes:
    """Zones x months: colour = VH increase (dB), symbols = optical check."""
    plt = _plt()
    nz, nm = len(res.zone_rows), len(res.months)
    row_of = {r["zone"]: k + 1 for k, r in enumerate(res.zone_rows)}
    m = np.full((nz, nm), np.nan)
    for (z, i), c in res.cells.items():
        if c.get("active") is not None:
            m[row_of[z] - 1, i] = c["dVH"]
    fig, ax = plt.subplots(figsize=(1.0 + 0.75 * nm, 1.2 + 0.55 * nz))
    im = ax.imshow(m, cmap="RdBu_r", vmin=-8, vmax=8, aspect="auto")
    for (z0, i), c in res.cells.items():
        z = row_of[z0]
        if c.get("active") is None:
            label = "base" if res.sar[i].get("baseline") else "n/a"
            ax.text(i, z - 1, label, ha="center", va="center", fontsize=8, color="grey")
            continue
        if c["active"]:
            ax.add_patch(plt.Rectangle((i - 0.5, z - 1.5), 1, 1, fill=False, ec="black", lw=2))
            eo = (c.get("eo") or {}).get("status")
            sym = {"confirmed": "EO ✓", "no visible change": "EO –", "no clear image": "cloud"}.get(eo, "")
            ax.text(i, z - 1, sym, ha="center", va="center", fontsize=8,
                    color="white" if abs(c["dVH"]) > 5 else "black", fontweight="bold")
    ax.set_xticks(range(nm), [w.start.strftime("%b\n%Y" if (i == 0 or w.start.month == 1) else "%b")
                              for i, w in enumerate(res.months)], fontsize=9)
    ax.set_yticks(range(nz), [f"{'Less ' if r.get('kind') == 'less' else 'Zone '}{r['zone']} ({r['area_ha']} ha)"
                              for r in res.zone_rows], fontsize=9)
    ax.set_title("Which zones are active when? (boxed = significant new radar return; "
                 "EO ✓ = optical confirms, EO – = no visible change, cloud = no clear image)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.025, label=f"radar VH change vs. {_vs(res)} (dB)")
    fig.tight_layout()
    return _fig_to_png(fig)


def fig_zone_strip(res, zone_row, s1: ImageStack, s2: ImageStack | None, pad: int = 12) -> bytes:
    """Per month: radar chip (top) and clearest optical chip (bottom) around one zone."""
    plt = _plt()
    import warnings

    r0, c0, r1, c1 = zone_row["bbox"]
    h, w = res.zones.shape
    sl = (slice(max(r0 - pad, 0), min(r1 + pad, h)), slice(max(c0 - pad, 0), min(c1 + pad, w)))
    zm = zone_row["_mask"][sl]
    nm = len(res.months)
    fig, axes = plt.subplots(2, nm, figsize=(1.7 * nm, 3.9), squeeze=False)
    for i, mw in enumerate(res.months):
        a1, a2 = axes[0, i], axes[1, i]
        st = s1.subset(mw)
        if len(st.dates):
            with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                vh = 10 * np.log10(np.nanmedian(st.data[..., st.bands.index("VH")], 0))[sl]
            a1.imshow(vh, cmap="gray", vmin=-28, vmax=-8)
        a1.contour(zm, [0.5], colors="red", linewidths=1)
        c = res.cells.get((zone_row["zone"], i), {})
        a1.set_title(mw.start.strftime("%b %y") + (" ●" if c.get("active") else ""), fontsize=9,
                     color="#ff6b6b" if c.get("active") else FG)
        if s2 is not None:
            s2m = s2.subset(mw)
            region = np.zeros(res.zones.shape, bool)
            region[sl] = True
            from pixel_patrol.analysis.buildup import clearest

            t = clearest(s2m, region, 0.6)
            if t is not None:
                img = np.stack([s2m.data[t][..., s2m.bands.index(b)] for b in ("B04", "B03", "B02")], -1)[sl]
                a2.imshow(_stretch(img))
                a2.set_title(str(s2m.dates[t])[5:], fontsize=8)
            else:
                a2.text(0.5, 0.5, "cloud", ha="center", va="center", transform=a2.transAxes,
                        color="grey")
            a2.contour(zm, [0.5], colors="red", linewidths=1)
        for a in (a1, a2):
            a.set_xticks([])
            a.set_yticks([])
    axes[0, 0].set_ylabel("radar VH", fontsize=9)
    axes[1, 0].set_ylabel("optical", fontsize=9)
    fig.tight_layout(pad=0.3)
    return _fig_to_png(fig)


_BUILDUP_CSS = """
.verdict{border-radius:8px;padding:1.2em 1.5em;margin:1em 0;font-size:1.05em}
.verdict.yes{background:#3a1d1f;border:2px solid #d62728}
.verdict.no{background:#17301c;border:2px solid #2ca02c}
.verdict.maybe{background:#33290f;border:2px solid #ffcc00}
.scans{font-size:.9em;color:#9aa0a6} .scans td{padding:.1em .8em .1em 0;text-align:left;border:0}
.verdict h2{margin-top:0} .verdict li{margin:.3em 0}
.zone{border-left:6px solid #888;padding-left:1em;margin:1.5em 0}
details{margin:1em 0} summary{cursor:pointer;font-weight:bold}
"""


def build_buildup_report(out_dir: Path, meta: dict, res, figures: dict, zone_strips: dict) -> Path:
    v = res.verdict
    li = "".join(f"<li>{html.escape(x)}</li>" for x in v["lines"])
    cls = "maybe" if v.get("fallback") else ("yes" if v["buildup"] else "no")
    scans = meta.get("scans") or []
    scan_rows = "".join(
        f"<tr><td>{i + 1}.</td><td>{html.escape(s['sensitivity'])} sensitivity</td>"
        f"<td>{html.escape(s['baseline'].replace('_', ' '))}</td>"
        f"<td>{'found activity' if s['found'] else 'nothing'}</td></tr>" for i, s in enumerate(scans))
    scan_html = f'<table class="scans">{scan_rows}</table>' if len(scans) > 1 else ""
    verdict = (f'<div class="verdict {cls}"><h2>{html.escape(v["headline"])}</h2>'
               f"<ul>{li}</ul>{scan_html}</div>")
    baseline = getattr(res, "baseline", "previous_year")
    how = {
        "previous_year": "<b>the same month one year earlier</b> (same season, so snow, crops and soil "
                         "moisture largely cancel)",
        "previous_month": "<b>the month before it</b>, month after month from the first month (which is "
                          "the baseline). Each bar is what changed during that month; something that "
                          "arrives and stays shows up once, when it arrives",
        "first_month": f"<b>the first month ({res.months[0].start:%B %Y})</b>, so each bar is the "
                       "cumulative change since then",
    }[baseline]
    explain = (f"<p>Each month of the study period is compared with {how}. Radar (Sentinel-1) shows where "
               "new strong reflectors appeared: vehicles, equipment, containers, new structures. "
               "Optical images (Sentinel-2) are then checked for a visible surface change in the same place. "
               "Only changes larger than the month's own noise level are counted.</p>")
    zones_html = []
    cols = _zone_colors(len(res.zone_rows))
    for r, col in zip(res.zone_rows, cols):
        less = r.get("kind") == "less"
        hexcol = "#1f77b4" if less else "#d62728"
        gm = f"https://www.google.com/maps/@{r['lat']},{r['lon']},17z/data=!3m1!1e3"
        eo = (f"Optical confirms a visible change in {', '.join(r['eo_confirmed_months'])}."
              if r["eo_confirmed_months"] else
              ("Optical shows no clear surface change when active." if r["eo_tested_months"]
               else "No cloud-free optical image while active."))
        what = (f"LESS radar-bright than {_vs(res)} (objects/structures gone)" if less else
                f"MORE radar-bright than {_vs(res)} (new objects/structures)")
        end = {True: "<b>still so</b> at the end", False: "not at the end",
               None: "active = changed that month"}[r["still_there_at_end"]]
        txt = (f"{what}. <b>{r['area_ha']} ha</b> at <a href='{gm}' target='_blank'>{r['lat']:.4f}N {r['lon']:.4f}E</a>. "
               f"First <b>{r['first']}</b>, strongest <b>{r['peak']}</b> ({r['peak_dVH']:+} dB), last "
               f"<b>{r['last']}</b>; {r['months_active']} month(s), "
               f"{end}. {eo}")
        zones_html.append(f'<div class="zone" style="border-color:{hexcol}"><h3>{"Less-zone" if less else "Zone"} {r["zone"]}</h3>'
                          f"<p>{txt}</p>{_img(zone_strips.get(r['zone']))}</div>")
    month_rows = []
    for w, s in zip(res.months, res.sar):
        month_rows.append({"month": w.start.strftime("%Y-%m") + (" (baseline)" if s.get("baseline") else ""),
                           "passes (ref/now)": "/".join(map(str, s["passes"])),
                           "new_ha": s.get("new_ha"), "removed_ha": s.get("removed_ha"),
                           "significance threshold ha": s.get("threshold_ha")})
    details = ("<details><summary>Method, data and limits</summary>"
               f"<p>Data: {html.escape(', '.join(meta['inputs']))}.</p>"
               + _table(month_rows, ["month", "passes (ref/now)", "new_ha", "removed_ha",
                                     "significance threshold ha"])
               + f"<ul><li>Radar: per-pixel median VV/VH per month; difference to {html.escape(_vs(res))}; "
                 "overall shift and patterns larger than ~300 m removed; compact areas &gt; 4 dB; only areas larger "
                 "than the noise floor (largest 'change' between odd and even passes of the same month) count.</li>"
                 "<li>Zones: all significant areas over all months, merged and numbered by size.</li>"
                 "<li>Optical: clearest Sentinel-2 scene of the month vs. the scenes before the zone became "
                 "active (snow kept); zone vs. a ring around it, so general snow/season differences cancel.</li>"
                 "<li>Area: imagery is downloaded for the AOI plus a 300 m margin (the filters need "
                 "surroundings); only change inside the AOI (dashed outline on the map) is counted.</li>"
                 "<li>Limits: 10 m pixels; individual vehicles are sub-pixel, so this measures the area where "
                 "metal/structures appeared, not a vehicle count. Wet snow and thaw affect radar. "
                 "No ground truth.</li></ul></details>")
    sections = [
        ("What is this?", explain),
        ("Month by month", _img(figures["chart"])),
        ("Where", _img(figures.get("locator")) + _img(figures["map"])),
        ("When each zone was active", _img(figures["table"])),
        ("Zones in detail (radar on top, optical below; ● = active month; red = more, blue = less)", "".join(zones_html)
         or "<p>No zones.</p>"),
        ("Details", details),
    ]
    body = verdict + "".join(f'<div class="card"><h2>{html.escape(h)}</h2>{c}</div>' for h, c in sections)
    out = out_dir / "report.html"
    out.write_text(f"""<!doctype html><html><head><meta charset="utf-8">
<title>{html.escape(meta['title'])}</title><style>{_CSS}{_BUILDUP_CSS}</style></head><body>
<h1>{html.escape(meta['title'])}</h1><p class="sub">{html.escape(meta['subtitle'])}</p>{body}
<p class="note">Generated by pixel-patrol. Copernicus Sentinel-1/2 data via openEO (CDSE).</p></body></html>""")
    return out
