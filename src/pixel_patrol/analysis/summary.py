"""Human-readable summary of a ChangeReport."""

from __future__ import annotations

from pixel_patrol.analysis.change import ChangeReport
from pixel_patrol.data.timeline import TimeWindow


def summarize(report: ChangeReport, before: TimeWindow, after: TimeWindow, top_n: int = 5) -> str:
    lines = [
        f"Compared {before.start}..{before.end} with {after.start}..{after.end}.",
        f"Usable (cloud-free) pixels: {report.valid_fraction:.0%}.",
        f"Changed area: {report.changed_fraction:.1%} of the usable area.",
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
    if report.new_objects:
        lines.append(f"\nNew objects detected: {len(report.new_objects)}")
        for o in report.new_objects[:top_n]:
            lines.append(f"  {o['label']} ~{o['area_ha']:.2f} ha at px {o['bbox_px']}")
    return "\n".join(lines)
