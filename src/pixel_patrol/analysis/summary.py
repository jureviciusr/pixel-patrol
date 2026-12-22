"""Human-readable summary of a ChangeReport."""

from __future__ import annotations

import numpy as np

from pixel_patrol.analysis.change import ChangeReport
from pixel_patrol.data.timeline import TimeWindow


def summarize(report: ChangeReport, before: TimeWindow, after: TimeWindow, top_n: int = 5,
              n_dates: tuple[int, int] | None = None, model: str | None = None) -> str:
    lines = [f"Compared {before.start}..{before.end} with {after.start}..{after.end}"
             + (f" using {model}." if model else ".")]
    if n_dates:
        lines.append(f"Clear acquisitions used: {n_dates[0]} before, {n_dates[1]} after.")
    lines += [
        f"Usable (cloud-free) pixels: {report.valid_fraction:.0%}.",
        f"Changed area: {report.changed_area_ha:.1f} ha ({report.changed_fraction:.1%} of usable area).",
    ]
    if report.valid_fraction < 0.3:
        lines.append("⚠ Low clear-sky coverage; results may be unreliable. Try a longer lookback.")

    lines.append("\nLand-cover change (ha):")
    for c, a in report.class_area_before_ha.items():
        b = report.class_area_after_ha.get(c, 0.0)
        if a or b:
            lines.append(f"  {c:<12} {a:>9.2f} -> {b:>9.2f}  ({b - a:+.2f})")

    if report.transitions_ha:
        lines.append("\nLargest transitions:")
        for k, v in list(report.transitions_ha.items())[:top_n]:
            lines.append(f"  {k:<28} {v:.2f} ha")
    if report.change_regions:
        lines.append("\nLargest change regions:")
        for i, r in enumerate(report.change_regions[:top_n], 1):
            loc = f"{r['lat']:.5f}N {r['lon']:.5f}E" if "lat" in r else f"px {r['centroid_px']}"
            kind = r["from"] if r["from"] == r["to"] else f"{r['from']} -> {r['to']}"
            score = f", score {r['score']:.2f}" if r.get("score") is not None else ""
            lines.append(f"  {i}. {r['area_ha']:6.2f} ha at {loc}  [{kind}{score}]")
    if report.new_objects:
        lines.append(f"\nNew objects detected: {len(report.new_objects)}")
        for o in report.new_objects[:top_n]:
            lines.append(f"  {o['label']} ~{o['area_ha']:.2f} ha at px {o['bbox_px']}")
    return "\n".join(lines)


def summarize_detections(det: dict, windows: list[dict], period: TimeWindow,
                         comparison: dict | None = None, ref_period: TimeWindow | None = None) -> str:
    """det = DetectionResult.to_dict()."""
    spots = det["spots"]
    long_term = [s for s in spots if s["kind"] == "long-term"]
    lines = [
        f"Objects on airfield hard surfaces, {period.start}..{period.end}",
        f"Apron/taxiway/runway area monitored: {det['apron_area_ha']:.0f} ha.",
        (f"Radar (S1) dates: {len(det['s1_dates'])}; clear optical (S2) dates: {len(det['s2_dates'])}"
        f" ({len(det['s2_skipped_cloudy'])} too cloudy)."),
        (f"Parking positions with objects: {len(spots)} ({len(long_term)} occupied on most dates, "
        f"{len(spots) - len(long_term)} intermittent); "
        f"{sum(1 for s in spots if s['confirmed'])} confirmed by both radar and optical."),
    ]
    if windows:
        lines.append("\nActivity (objects per date, radar | optical):")
        for w in windows:
            s1 = f"{w['S1_mean']} avg / {w['S1_max']} max" if w["S1_mean"] is not None else "n/a"
            s2 = f"{w['S2_mean']} avg / {w['S2_max']} max" if w["S2_mean"] is not None else "n/a"
            lines.append(f"  {w['window']:<15} S1 {s1:<18} | S2 {s2}  ({w['spots_used']} positions used)")
    pd = det["per_date"]["S1"]
    if len(pd) >= 4:
        dates = sorted(pd)
        half = len(dates) // 2
        first = np.mean([pd[d] for d in dates[:half]])
        last = np.mean([pd[d] for d in dates[half:]])
        trend = "more" if last > first * 1.2 else "fewer" if last < first / 1.2 else "about the same number of"
        lines.append(f"Trend: {trend} objects in the second half of the period "
                     f"({first:.1f} -> {last:.1f} per radar date).")
    if det.get("noisy_dates", {}).get("S1"):
        lines.append(f"Noisy radar dates (snow/rain?): {', '.join(det['noisy_dates']['S1'])}")
    if comparison and ref_period:
        c = comparison
        lines += [
            f"\nCompared with {ref_period.start}..{ref_period.end}:",
            f"  objects per radar date: {c['objects_per_date_S1'][0]} -> {c['objects_per_date_S1'][1]}",
            f"  objects per optical date: {c['objects_per_date_S2'][0]} -> {c['objects_per_date_S2'][1]}",
            (f"  regularly used positions: {c['regular_spots'][0]} -> {c['regular_spots'][1]} "
            f"({c['spots_both']} in both, {len(c['spots_only_after'])} new, "
            f"{len(c['spots_only_before'])} no longer used)"),
        ]
    return "\n".join(lines)
