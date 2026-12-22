"""Dependency-free SVG chart generation from real measured data.

Charts are always written together with a CSV file of the exact plotted data
so every figure can be traced back to measured values.
"""

from __future__ import annotations

import csv
import html
from pathlib import Path
from typing import Iterable, Sequence

PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2",
           "#ca8a04", "#db2777", "#4b5563"]


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(header))
        writer.writerows(rows)


def _nice_range(values: Sequence[float]) -> tuple[float, float]:
    lo, hi = min(values), max(values)
    if lo == hi:
        delta = abs(lo) * 0.1 or 1.0
        lo, hi = lo - delta, hi + delta
    pad = (hi - lo) * 0.08
    return lo - pad, hi + pad


def line_chart(
    series: dict[str, list[tuple[float, float]]],
    *,
    title: str,
    x_label: str,
    y_label: str,
    svg_path: str | Path,
    csv_path: str | Path | None = None,
    width: int = 720,
    height: int = 420,
) -> Path:
    """Line chart: series = {label: [(x, y), ...]}."""
    svg_path = Path(svg_path)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    clean = {name: pts for name, pts in series.items() if pts}
    if not clean:
        raise ValueError("line_chart requires at least one non-empty series")
    all_x = [x for pts in clean.values() for x, _ in pts]
    all_y = [y for pts in clean.values() for _, y in pts]
    x0, x1 = _nice_range([float(v) for v in all_x])
    y0, y1 = _nice_range([float(v) for v in all_y])
    left, right, top, bottom = 70, 20, 48, 56
    plot_w, plot_h = width - left - right, height - top - bottom

    def sx(x: float) -> float:
        return left + (x - x0) / (x1 - x0) * plot_w

    def sy(y: float) -> float:
        return top + plot_h - (y - y0) / (y1 - y0) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        f'<text x="{width/2}" y="26" text-anchor="middle" font-size="16" font-weight="bold">'
        f'{html.escape(title)}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#111"/>',
        f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#111"/>',
    ]
    for i in range(5):
        frac = i / 4
        yv = y0 + (y1 - y0) * frac
        py = sy(yv)
        parts.append(
            f'<line x1="{left}" y1="{py:.1f}" x2="{left+plot_w}" y2="{py:.1f}" '
            f'stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left-8}" y="{py+4:.1f}" text-anchor="end" font-size="11">'
            f'{yv:.4g}</text>'
        )
    for i in range(5):
        frac = i / 4
        xv = x0 + (x1 - x0) * frac
        px = sx(xv)
        parts.append(
            f'<text x="{px:.1f}" y="{top+plot_h+18}" text-anchor="middle" font-size="11">'
            f'{xv:.4g}</text>'
        )
    parts.append(
        f'<text x="{left+plot_w/2}" y="{height-12}" text-anchor="middle" font-size="12">'
        f'{html.escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="16" y="{top+plot_h/2}" text-anchor="middle" font-size="12" '
        f'transform="rotate(-90 16 {top+plot_h/2})">{html.escape(y_label)}</text>'
    )
    for idx, (name, pts) in enumerate(clean.items()):
        color = PALETTE[idx % len(PALETTE)]
        sorted_pts = sorted(pts)
        poly = " ".join(f"{sx(float(x)):.1f},{sy(float(y)):.1f}" for x, y in sorted_pts)
        parts.append(f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2"/>')
        for x, y in sorted_pts:
            parts.append(f'<circle cx="{sx(float(x)):.1f}" cy="{sy(float(y)):.1f}" r="2.5" fill="{color}"/>')
        lx = left + 12 + idx * 150
        parts.append(
            f'<line x1="{lx}" y1="{top-14}" x2="{lx+18}" y2="{top-14}" stroke="{color}" stroke-width="3"/>'
            f'<text x="{lx+24}" y="{top-10}" font-size="11">{html.escape(name)}</text>'
        )
    parts.append("</svg>")
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    if csv_path is not None:
        rows = [(name, x, y) for name, pts in clean.items() for x, y in pts]
        _write_csv(Path(csv_path), ["series", x_label, y_label], rows)
    return svg_path


def bar_chart(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    title: str,
    y_label: str,
    svg_path: str | Path,
    csv_path: str | Path | None = None,
    width: int = 760,
    height: int = 420,
    value_format: str = "{:.4g}",
) -> Path:
    svg_path = Path(svg_path)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    if not labels or len(labels) != len(values):
        raise ValueError("bar_chart requires matching non-empty labels and values")
    y0, y1 = _nice_range([0.0, *[float(v) for v in values]])
    left, right, top, bottom = 76, 20, 50, 80
    plot_w, plot_h = width - left - right, height - top - bottom

    def sy(y: float) -> float:
        return top + plot_h - (y - y0) / (y1 - y0) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        f'<text x="{width/2}" y="26" text-anchor="middle" font-size="16" font-weight="bold">'
        f'{html.escape(title)}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#111"/>',
        f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#111"/>',
    ]
    for i in range(5):
        frac = i / 4
        yv = y0 + (y1 - y0) * frac
        py = sy(yv)
        parts.append(
            f'<line x1="{left}" y1="{py:.1f}" x2="{left+plot_w}" y2="{py:.1f}" stroke="#e5e7eb"/>'
            f'<text x="{left-8}" y="{py+4:.1f}" text-anchor="end" font-size="11">{yv:.4g}</text>'
        )
    parts.append(
        f'<text x="16" y="{top+plot_h/2}" text-anchor="middle" font-size="12" '
        f'transform="rotate(-90 16 {top+plot_h/2})">{html.escape(y_label)}</text>'
    )
    slot = plot_w / len(labels)
    bar_w = slot * 0.62
    for idx, (label, value) in enumerate(zip(labels, values)):
        cx = left + slot * (idx + 0.5)
        py = sy(float(value))
        color = PALETTE[idx % len(PALETTE)]
        parts.append(
            f'<rect x="{cx-bar_w/2:.1f}" y="{py:.1f}" width="{bar_w:.1f}" '
            f'height="{top+plot_h-py:.1f}" fill="{color}" opacity="0.85"/>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{py-4:.1f}" text-anchor="middle" font-size="10">'
            f'{html.escape(value_format.format(float(value)))}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{top+plot_h+16}" text-anchor="middle" font-size="11">'
            f'{html.escape(str(label))}</text>'
        )
    parts.append("</svg>")
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    if csv_path is not None:
        _write_csv(Path(csv_path), ["label", y_label], zip(labels, values))
    return svg_path


__all__ = ["bar_chart", "line_chart"]
