"""Month-by-month build-up analysis: SAR finds new metal/structures, EO confirms.

For every study month M, compared with a baseline (``BASELINES``):
  * previous_month (default): M vs. M-1, i.e. month after month from the start month;
  * first_month: M vs. the start month (cumulative change since the start);
  * previous_year: M vs. the same month a year earlier (seasonally matched: snow, crops, soil).
  * SAR: per-pixel median VV/VH of M vs. the baseline month, global shift and field-scale
    (~300 m) patterns removed.
    Compact areas with > 4 dB increase that are larger than the month's noise floor
    (odd-vs-even pass split) are "new radar-bright areas" (metal, vehicles, structures).
  * Zones: all significant areas from all months are merged into fixed, numbered zones,
    so the same place can be followed through time (appear -> peak -> leave).
  * EO: in the clearest Sentinel-2 scene of M (and of the months before the zone appeared), does the
    zone's surface change more than its surroundings? (normalised by a ring around the zone, so
    snow / season differences cancel). Gives "confirmed", "no visible change" or "no clear image".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
from dateutil.relativedelta import relativedelta
from scipy import ndimage

from pixel_patrol.analysis import site
from pixel_patrol.data.stack import ImageStack
from pixel_patrol.data.timeline import TimeWindow

EO_BANDS = ("B02", "B03", "B04", "B08", "B11")


@dataclass
class BuildupParams:
    site: site.SiteParams = field(default_factory=site.SiteParams)
    zone_min_ha: float = 0.5
    active_share: float = 0.25      # zone active in a month if >= 25% of it is significant ...
    active_db: float = 3.0          # ... or its mean VH increase is >= 3 dB
    eo_min_clear: float = 0.6
    eo_score: float = 1.3           # zone texture (vs. ring) now / before activity to call "confirmed"
    ring_px: tuple[int, int] = (2, 12)
    buildup_min_ha: float = 2.0     # verdict: peak new area at least this ...
    buildup_min_months: int = 2     # ... in at least this many consecutive months
    background_factor: float = 2.5  # ... and >= 2.5x the typical month (normal background change)
    buildup_min_share: float = 0.1  # small AOIs: buildup_min_ha is capped at this share of the area
    # Noise floor: None = chance clusters over the whole downloaded grid (conservative);
    # N metres = only within the AOI grown by N m (the chance of a large random cluster
    # grows with the area searched, so this is the fair test for a small AOI).
    noise_margin_m: float | None = None


def sensitive_params() -> BuildupParams:
    """Fallback scan when the normal one finds nothing: weaker (3 dB) and smaller (0.1 ha)
    changes, noise judged locally. Finds small structures / slow change; more false alarms."""
    return BuildupParams(site=site.SiteParams(change_db=3.0, min_significant_ha=0.1),
                         zone_min_ha=0.1, active_db=2.0, buildup_min_ha=0.3, noise_margin_m=100.0)


# baseline id -> (wording used in reports, "compared with ...")
BASELINES = {
    "previous_month": "the previous month",
    "first_month": "the first month",
    "previous_year": "the same month a year earlier",
}


def reference_windows(months: list[TimeWindow], baseline: str) -> list[TimeWindow | None]:
    """Baseline window for each study month (None = this month is itself the baseline)."""
    if baseline == "previous_year":
        return [m.previous_year() for m in months]
    if baseline == "previous_month":
        return [None, *months[:-1]]
    if baseline == "first_month":
        return [None, *([months[0]] * (len(months) - 1))]
    raise ValueError(f"Unknown baseline {baseline!r} (use one of {', '.join(BASELINES)})")


def data_start(months: list[TimeWindow], baseline: str):
    """First date that has to be downloaded."""
    return months[0].previous_year().start if baseline == "previous_year" else months[0].start


def month_windows(start: str, end: str) -> list[TimeWindow]:
    a = date.fromisoformat(start + "-01")
    b = date.fromisoformat(end + "-01")
    out = []
    while a <= b:
        out.append(TimeWindow(a, a + relativedelta(months=1) - relativedelta(days=1)))
        a += relativedelta(months=1)
    return out


def _sub(stack: ImageStack, w: TimeWindow) -> ImageStack:
    return stack.subset(w)


# ------------------------------------------------------------------ SAR
class ChangeCache:
    """Change maps depend only on the passes and the filter sizes, not on the detection
    thresholds, so they are shared between months and between the normal and fallback scans."""

    def __init__(self):
        self._d: dict = {}

    @staticmethod
    def _key(st: ImageStack) -> tuple:
        return (tuple(st.dates), st.data.shape)

    def change(self, ref: ImageStack, now: ImageStack, sp: site.SiteParams, valid: np.ndarray) -> dict:
        k = ("c", self._key(ref), self._key(now), sp.highpass_px, sp.smooth_px, valid.tobytes())
        if k not in self._d:
            self._d[k] = site.backscatter_change(ref, now, sp, valid)
        return self._d[k]

    def noise(self, st: ImageStack, sp: site.SiteParams) -> dict | None:
        k = ("n", self._key(st), sp.highpass_px, sp.smooth_px)
        if k not in self._d:
            self._d[k] = site.noise_change(st, sp)
        return self._d[k]


def sar_month(s1_now: ImageStack, s1_ref: ImageStack, valid: np.ndarray, p: BuildupParams,
              pixel_area_ha: float, region: np.ndarray | None = None,
              noise_region: np.ndarray | None = None, cache: ChangeCache | None = None) -> dict:
    """`valid`: where the filters are reliable (the downloaded context area minus a border).
    `region`: where change is reported (the user's AOI); defaults to `valid`."""
    sp = p.site
    cache = cache or ChangeCache()
    ch = cache.change(s1_ref, s1_now, sp, valid)
    if region is not None:
        ch = {k: np.where(region, v, 0.0) for k, v in ch.items()}
    noise = [n for n in (site.noise_floor_ha(st, sp, pixel_area_ha, noise_region, cache.noise(st, sp))
                         for st in (s1_ref, s1_now)) if n is not None]
    thr = max([sp.min_significant_ha, *(1.1 * n for n in noise)])
    masks = {}
    for sign, name in ((1, "new"), (-1, "removed")):
        m = (sign * ch["VV"] > sp.change_db) | (sign * ch["VH"] > sp.change_db)
        lab, n = ndimage.label(m, np.ones((3, 3)))
        if n:
            sizes = ndimage.sum(m, lab, range(1, n + 1)) * pixel_area_ha
            m = np.isin(lab, np.nonzero(sizes >= thr)[0] + 1)
        masks[name] = m
    return {"change": ch, "threshold_ha": round(thr, 2), "noise_ha": noise,
            "new": masks["new"], "removed": masks["removed"],
            "new_ha": round(float(masks["new"].sum() * pixel_area_ha), 2),
            "removed_ha": round(float(masks["removed"].sum() * pixel_area_ha), 2),
            "passes": (len(s1_ref.dates), len(s1_now.dates))}


def make_zones(new_masks: list[np.ndarray], p: BuildupParams, pixel_area_ha: float) -> np.ndarray:
    """Union of significant 'new' areas over all months -> labelled zones (0 = none)."""
    u = np.any(new_masks, axis=0) if new_masks else np.zeros((1, 1), bool)
    u = ndimage.binary_closing(ndimage.binary_dilation(u, iterations=1), np.ones((3, 3)))
    lab, n = ndimage.label(u, np.ones((3, 3)))
    keep = np.zeros_like(lab)
    sizes = np.asarray(ndimage.sum(u, lab, range(1, n + 1)) * pixel_area_ha if n else [])
    big = [i for i in np.argsort(-sizes) if sizes[i] >= p.zone_min_ha]   # 1 = largest
    for k, i in enumerate(big, 1):
        keep[lab == i + 1] = k
    return keep


def _is_active(x: dict, zm: np.ndarray, kind: str, p: BuildupParams) -> tuple[bool, float, float]:
    key, sign = ("new", 1) if kind == "more" else ("removed", -1)
    share, dvh = float(x[key][zm].mean()), float(x["change"]["VH"][zm].mean())
    return (share >= p.active_share or sign * dvh >= p.active_db), share, dvh


def _drop_inactive(zones: np.ndarray, sar: list[dict], p: BuildupParams, kind: str = "more") -> np.ndarray:
    """Keep only zones that are active in at least one month; renumber by peak activity."""
    keep = []
    for z in range(1, int(zones.max()) + 1):
        zm = zones == z
        score = 0.0
        for x in sar:
            if "new" not in x:
                continue
            act, _share, dvh = _is_active(x, zm, kind, p)
            dvh = abs(dvh)
            if act:
                score = max(score, zm.sum() * max(dvh, 0.1))
        if score:
            keep.append((score, z))
    out = np.zeros_like(zones)
    for k, (_, z) in enumerate(sorted(keep, reverse=True), 1):
        out[zones == z] = k
    return out


# ------------------------------------------------------------------ EO
def clearest(s2: ImageStack, region: np.ndarray, min_clear: float) -> int | None:
    if s2 is None or not len(s2.dates) or not region.any():
        return None
    v = np.array([s2.valid[t][region].mean() for t in range(len(s2.dates))])
    t = int(v.argmax())
    return t if v[t] >= min_clear else None


def _texture(img_vis: np.ndarray) -> np.ndarray:
    """Local contrast (3x3 std / mean) of visible brightness: rows of vehicles, tents and
    containers make a fine-grained, high-contrast pattern; fields, forest canopy and snow are smooth."""
    b = np.nan_to_num(img_vis.mean(-1))
    m = ndimage.uniform_filter(b, 3)
    v = ndimage.uniform_filter(b * b, 3) - m * m
    return np.sqrt(np.clip(v, 0, None)) / (m + 50.0)


def _snowy(s2: ImageStack, t: int, region: np.ndarray) -> bool:
    g, sw = s2.data[t][..., s2.bands.index("B03")], s2.data[t][..., s2.bands.index("B11")]
    with np.errstate(divide="ignore", invalid="ignore"):
        ndsi = (g - sw) / (g + sw)
    return bool(np.nanmean(ndsi[region] > 0.4) > 0.5)


def _zone_texture_ratio(s2: ImageStack, t: int, zone: np.ndarray, ring: np.ndarray) -> float | None:
    vis = s2.data[t][..., [s2.bands.index(b) for b in ("B02", "B03", "B04")]]
    ok = np.isfinite(vis).all(-1)
    if ok[zone].mean() < 0.6 or ok[ring].mean() < 0.6:
        return None
    tex = _texture(vis)
    rz, rr = np.median(tex[zone & ok]), np.median(tex[ring & ok])
    return float(rz / (rr + 1e-6))


def eo_zone_check(s2: ImageStack, month: TimeWindow, before: TimeWindow, zone: np.ndarray,
                  other_zones: np.ndarray, p: BuildupParams) -> dict:
    """Does optical show more fine-grained structure in the zone (vs. its surroundings) now than
    before the zone became active? Same-scene ratios cancel snow / season / illumination."""
    outer = ndimage.binary_dilation(zone, iterations=p.ring_px[1])
    inner = ndimage.binary_dilation(zone, iterations=p.ring_px[0])
    ring = outer & ~inner & ~other_zones
    now = s2.subset(month)
    t = clearest(now, outer, p.eo_min_clear)
    if t is None:
        return {"status": "no clear image", "score": None, "date_now": None, "date_ref": None}
    r_now = _zone_texture_ratio(now, t, zone, ring)
    snow_now = _snowy(now, t, outer)
    pre = s2.subset(before)
    cands = [(i, _zone_texture_ratio(pre, i, zone, ring)) for i in range(len(pre.dates))]
    cands = [(i, r) for i, r in cands if r is not None]
    same = [(i, r) for i, r in cands if _snowy(pre, i, outer) == snow_now] or cands
    if r_now is None or not same:
        return {"status": "no clear image", "score": None, "date_now": str(now.dates[t]), "date_ref": None}
    r_ref = float(np.median([r for _, r in same]))
    score = r_now / max(r_ref, 1e-6)
    return {"status": "confirmed" if (score >= p.eo_score and r_now >= 1.2) else "no visible change",
            "score": round(score, 2), "texture_now": round(r_now, 2), "texture_before": round(r_ref, 2),
            "snow": snow_now, "date_now": str(now.dates[t]),
            "date_ref": f"{len(same)} scenes {before.start}..{before.end}"}


# ------------------------------------------------------------------ orchestration
@dataclass
class BuildupResult:
    months: list[TimeWindow]
    sar: list[dict]
    zones: np.ndarray
    zone_rows: list[dict]           # per zone summary
    cells: dict                     # (zone_id, month_idx) -> dict(dVH, dVV, share, active, eo)
    verdict: dict
    less_zones: np.ndarray | None = None   # areas with LESS radar return than the baseline
    baseline: str = "previous_month"
    region: np.ndarray | None = None       # AOI mask on the grid (None = whole grid)


def analyse(s1: ImageStack, s2: ImageStack | None, months: list[TimeWindow],
            to_lonlat, p: BuildupParams | None = None, baseline: str = "previous_month",
            region: np.ndarray | None = None, cache: ChangeCache | None = None) -> BuildupResult:
    """`region`: boolean AOI mask on the s1 grid. Pass it when the data covers a context buffer
    around the AOI (filters need ~150 m of surroundings); only change inside it is reported."""
    from dataclasses import replace

    p = p or BuildupParams()
    cache = cache or ChangeCache()
    area = s1.pixel_area_ha
    refs = reference_windows(months, baseline)
    s1_now = [_sub(s1, m) for m in months]
    s1_ref = [_sub(s1, r) if r is not None else None for r in refs]
    valid = site.footprint([x for x in s1_now + s1_ref if x is not None and len(x.dates)], p.site)
    if region is not None:
        report = region & valid
        # Verdict thresholds are absolute hectares; a small AOI could never reach them.
        region_ha = float(report.sum() * area)
        p = replace(p, buildup_min_ha=min(p.buildup_min_ha,
                                          max(p.site.min_significant_ha, p.buildup_min_share * region_ha)))
    else:
        report = None
    noise_region = None
    if p.noise_margin_m is not None:
        px_m = float(np.sqrt(area * 1e4))
        base = report if report is not None else valid
        noise_region = ndimage.binary_dilation(base, iterations=max(int(p.noise_margin_m / px_m), 1)) & valid
    sar = []
    for a, b in zip(s1_now, s1_ref):
        if b is None:
            sar.append({"missing": True, "baseline": True, "new_ha": None, "removed_ha": None,
                        "passes": (len(a.dates), len(a.dates))})
        elif len(a.dates) < 2 or len(b.dates) < 2:
            sar.append({"missing": True, "new_ha": None, "removed_ha": None,
                        "passes": (len(b.dates), len(a.dates))})
        else:
            sar.append(sar_month(a, b, valid, p, area, report, noise_region, cache))
    zones = _drop_inactive(make_zones([x["new"] for x in sar if "new" in x], p, area), sar, p, "more")
    less = _drop_inactive(make_zones([x["removed"] for x in sar if "removed" in x], p, area), sar, p, "less")
    cells, rows = {}, []
    for kind, zl, prefix in (("more", zones, ""), ("less", less, "L")):
        for z in range(1, int(zl.max()) + 1):
            zid = f"{prefix}{z}"
            zm = zl == z
            actives = []
            for i, x in enumerate(sar):
                if x.get("missing"):
                    cells[(zid, i)] = {"active": None}
                    actives.append(False)
                    continue
                act, share, dvh = _is_active(x, zm, kind, p)
                cells[(zid, i)] = {"active": act, "share": round(share, 2), "dVH": round(dvh, 1),
                                   "dVV": round(float(x["change"]["VV"][zm].mean()), 1), "eo": None}
                actives.append(act)
            if any(actives) and s2 is not None:
                fa = actives.index(True)
                # Optical "before": the 12 months before the zone became active (only what was
                # downloaded: with a monthly baseline the data starts at the first month).
                lo = months[fa].start - relativedelta(months=12)
                if baseline != "previous_year":
                    lo = max(lo, months[0].start)
                before = TimeWindow(lo, months[fa].start - relativedelta(days=1))
                others = ((zones > 0) | (less > 0)) & ~zm
                for i, act in enumerate(actives):
                    if act:
                        e = eo_zone_check(s2, months[i], before, zm, others, p)
                        if kind == "less" and e.get("score") is not None:   # texture should DROP
                            e["status"] = ("confirmed" if e["score"] <= 1 / p.eo_score
                                           else "no visible change")
                        cells[(zid, i)]["eo"] = e
            act_idx = [i for i, act in enumerate(actives) if act]
            rr, cc = np.nonzero(zm)
            lon, lat = to_lonlat(rr.mean(), cc.mean())
            sign = 1 if kind == "more" else -1
            peak = max(act_idx, key=lambda i: sign * cells[(zid, i)]["dVH"]) if act_idx else None
            eo_conf = [months[i].start.strftime("%b %Y") for i in act_idx
                       if (cells[(zid, i)].get("eo") or {}).get("status") == "confirmed"]
            eo_tested = [i for i in act_idx if (cells[(zid, i)].get("eo") or {}).get("status") in
                         ("confirmed", "no visible change")]
            rows.append({
                "zone": zid, "kind": kind, "area_ha": round(float(zm.sum() * area), 2),
                "lat": round(lat, 5), "lon": round(lon, 5),
                "first": months[act_idx[0]].start.strftime("%b %Y") if act_idx else None,
                "peak": months[peak].start.strftime("%b %Y") if peak is not None else None,
                "peak_dVH": cells[(zid, peak)]["dVH"] if peak is not None else None,
                "last": months[act_idx[-1]].start.strftime("%b %Y") if act_idx else None,
                "months_active": len(act_idx),
                # With a month-to-month baseline "active" means "changed this month", so whether
                # it is still there at the end is not known from activity alone.
                "still_there_at_end": (bool(actives[-1]) if actives else False)
                if baseline != "previous_month" else None,
                "eo_confirmed_months": eo_conf, "eo_tested_months": len(eo_tested),
                "bbox": [int(rr.min()), int(cc.min()), int(rr.max()) + 1, int(cc.max()) + 1],
                "_mask": zm,
            })
    verdict = _verdict(months, sar, rows, p, baseline)
    return BuildupResult(months, sar, zones, rows, cells, verdict, less, baseline, report)


def found_activity(res: BuildupResult) -> bool:
    """Any significant new or removed radar-bright area in any month."""
    return any((x.get("new_ha") or 0) > 0 or (x.get("removed_ha") or 0) > 0 for x in res.sar)


def analyse_with_fallback(s1: ImageStack, s2: ImageStack | None, months: list[TimeWindow], to_lonlat,
                          baseline: str = "previous_month", region: np.ndarray | None = None,
                          fallback: bool = True) -> tuple[BuildupResult, list[dict]]:
    """Normal scan; if it finds nothing, rescan with high sensitivity (same baseline), and for a
    month-to-month baseline also cumulatively vs. the first month (slow change never crosses the
    monthly threshold). Returns the first scan that found something (else the normal one) and a
    log of all scans run. A fallback result is marked low-confidence in its verdict."""
    plan = [("normal", baseline, BuildupParams())]
    if fallback:
        plan.append(("high", baseline, sensitive_params()))
        if baseline == "previous_month" and len(months) > 1:
            plan.append(("high", "first_month", sensitive_params()))
    scans, first, cache = [], None, ChangeCache()
    for sensitivity, b, p in plan:
        res = analyse(s1, s2, months, to_lonlat, p=p, baseline=b, region=region, cache=cache)
        hit = found_activity(res)
        scans.append({"sensitivity": sensitivity, "baseline": b, "found": hit,
                      "headline": res.verdict["headline"]})
        first = first or res
        if hit:
            break
    else:  # nothing anywhere: report the normal scan, saying what else was tried
        if len(scans) > 1:
            tried = " and ".join("cumulative vs. the first month" if s["baseline"] == "first_month"
                                 else f"vs. {BASELINES[s['baseline']]}" for s in scans[1:])
            first.verdict["lines"].append(
                f"Also rescanned with high sensitivity (3 dB, ≥ 0.1 ha), {tried}: nothing found either.")
        return first, scans
    if len(scans) > 1:
        _mark_fallback(res, scans)
    return res, scans


def _mark_fallback(res: BuildupResult, scans: list[dict]) -> None:
    s = scans[-1]
    how = ("cumulative vs. " + res.months[0].start.strftime("%B %Y")) if s["baseline"] == "first_month" \
        else f"vs. {BASELINES[s['baseline']]}"
    v = res.verdict
    v.update(fallback=True, sensitivity="high", confidence="low",
             headline=f"LOW-CONFIDENCE: {v['headline']}")
    v["lines"] = [
        (f"Nothing at normal sensitivity (4 dB, ≥ 0.3 ha). Found by the high-sensitivity rescan "
         f"(3 dB, ≥ 0.1 ha, noise judged within 100 m of the AOI), {how}."),
        ("Small or weak radar changes: could be a small structure, vehicles, or slow change, but also "
         "vegetation, moisture or snow. Check the zone strips and optical images before relying on it."),
        *v["lines"],
    ]


def _verdict(months, sar, rows, p: BuildupParams, baseline: str = "previous_month") -> dict:
    vs = BASELINES[baseline]
    new = [x["new_ha"] or 0.0 for x in sar]
    rem = [x["removed_ha"] or 0.0 for x in sar]
    compared = [i for i, x in enumerate(sar) if not x.get("missing")]
    if not any(new):
        return {"buildup": False, "headline": "No significant new radar-bright areas found.",
                "lines": [f"{len(compared)} month(s) compared with {vs}."]}
    # Background over compared months only (the baseline month itself has no value).
    new_c, rem_c = [new[i] for i in compared], [rem[i] for i in compared]
    background = float(np.percentile(new_c, 25))  # robust even if the build-up spans half the period
    # A build-up month: clearly above the normal month-to-month background AND one-sided
    # (much more appeared than disappeared vs. the baseline).
    flag = [n >= max(p.buildup_min_ha, p.background_factor * background) and n >= 2 * r
            for n, r in zip(new, rem)]
    runs, cur = [], []
    for i, f in enumerate(flag):
        if f:
            cur.append(i)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    longest = max(runs, key=len) if runs else []
    buildup = len(longest) >= p.buildup_min_months
    sequential = baseline == "previous_month"
    if sequential and not buildup:
        # Month-to-month, something that arrives and stays is "new" in one month only. Count it
        # if it isn't reversed later (snow/ice spikes and short visits are removed again).
        lasting = [i for i, f in enumerate(flag)
                   if f and i < len(months) - 1 and sum(rem[i + 1:]) < 0.5 * new[i]]
        if lasting:
            longest, buildup = [max(lasting, key=lambda i: new[i])], True
    peak_i = int(np.argmax(new))
    fmt = lambda i: months[i].start.strftime("%B %Y")
    lines = [f"Each month compared with {vs}.",
             (f"Normal background: about {background:.1f} ha/month of new and "
              f"{np.percentile(rem_c, 25):.1f} ha/month of removed radar-bright area (ordinary change).")]
    if buildup:
        a, b = longest[0], longest[-1]
        growth = " → ".join(f"{new[i]:.1f}" for i in longest)
        lines.append(f"Build-up from {fmt(a)} to {fmt(b)}: new area grew {growth} ha "
                     f"(peak {new[peak_i]:.1f} ha in {fmt(peak_i)}, {new[peak_i] / max(background, 0.1):.0f}× background).")
        # earliest activity of the zones that make up the build-up (can precede the area threshold)
        bz = [r for r in rows if r["peak"] and any(r["peak"] == months[i].start.strftime("%b %Y") for i in longest)]
        if bz:
            firsts = sorted(bz, key=lambda r: months.index(next(m for m in months
                                                             if m.start.strftime("%b %Y") == r["first"])))
            if firsts[0]["first"] != months[a].start.strftime("%b %Y"):
                lines.append(f"First signs already in {firsts[0]['first']} (Zone {firsts[0]['zone']}).")
        after = list(range(b + 1, len(months)))
        if after and sequential:
            later_rem = sum(rem[b + 1:])
            lines.append(f"Afterwards ({fmt(after[0])} – {fmt(after[-1])}): {later_rem:.1f} ha of radar-bright "
                         "area disappeared again → " + ("most of it stayed." if later_rem < 0.5 * sum(
                             new[i] for i in longest) else "much of it left again."))
        elif after:
            j = after[0]
            gone = new[j] < max(p.buildup_min_ha, p.background_factor * background)
            staying = [r["zone"] for r in rows if r["kind"] == "more" and r["still_there_at_end"]]
            if gone and staying:
                tail = (f"below the build-up threshold, but zone(s) {', '.join(map(str, staying))} "
                        "still active at the end: partly still there.")
            else:
                tail = "back to background: most of it left." if gone else "still elevated."
            lines.append(f"Afterwards, {fmt(j)}: {new[j]:.1f} ha → {tail}")
        else:
            lines.append("Still elevated at the end of the period.")
    rflag = [r >= max(p.buildup_min_ha, p.background_factor * float(np.percentile(rem_c, 25))) and r >= 2 * n
             for n, r in zip(new, rem)]
    if any(rflag):
        ms = [months[i].start.strftime("%b %Y") for i, f in enumerate(rflag) if f]
        top_less = [r for r in rows if r["kind"] == "less"][:3]
        lines.append(f"Decrease: less radar-bright area than {vs} in {', '.join(ms)} "
                     f"(up to {max(rem):.1f} ha)" + (", mainly " + "; ".join(
                         f"zone {r['zone']} ({r['area_ha']} ha at {r['lat']:.4f}N {r['lon']:.4f}E)"
                         for r in top_less) if top_less else "") + ".")
    for r in [r for r in rows if r["months_active"] and r["kind"] == "more"][:4]:
        eo = (f"optical confirms ({', '.join(r['eo_confirmed_months'])})" if r["eo_confirmed_months"]
              else "not confirmed by optical" if r["eo_tested_months"] else "no clear optical image")
        lines.append(f"Zone {r['zone']}: {r['area_ha']} ha at {r['lat']:.4f}N {r['lon']:.4f}E, "
                     f"{r['first']} → {r['last']}, strongest {r['peak']}; {eo}"
                     + {True: "; still there at the end.", False: "; gone at the end.", None: "."}[
                         r["still_there_at_end"]])
    conf = [r for r in rows if r["eo_confirmed_months"] and r["kind"] == "more"]
    tested = [r for r in rows if r["eo_tested_months"] and r["kind"] == "more"]
    lines.append(f"Optical (Sentinel-2) confirms {len(conf)} of {len(tested)} 'more' zones that had a clear "
                 f"image while active.")
    single = [i for i, f in enumerate(flag) if f and not (i in longest and buildup)]
    winter = [i for i in single if months[i].start.month in (12, 1, 2, 3)]
    if winter:
        lines.append("Single-month winter spike(s) in " + ", ".join(fmt(i) for i in winter)
                     + ": often snow/ice on paved surfaces rather than objects; check the zone strips.")
    if buildup:
        head = (f"BUILD-UP DETECTED: {fmt(longest[0])} – {fmt(longest[-1])}, "
                f"peak {new[peak_i]:.1f} ha of new metal/structure-like radar returns in {fmt(peak_i)}")
    else:
        head = (f"NO CLEAR BUILD-UP: largest month {fmt(peak_i)} with {new[peak_i]:.1f} ha "
                f"(background {background:.1f} ha)")
    return {"buildup": bool(buildup), "headline": head, "lines": lines, "series_ha": new,
            "background_ha": background, "peak_month": months[peak_i].start.strftime("%b %Y"),
            "buildup_months": [months[i].start.strftime("%Y-%m") for i in longest] if buildup else []}
