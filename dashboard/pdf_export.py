"""Full Results-page export as a portrait A4 PDF."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any
from xml.sax.saxutils import escape

import pandas as pd
from matplotlib.figure import Figure
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Usable width inside the A4 margins used below.
_CONTENT_WIDTH = A4[0] - 4 * cm


def _table_style() -> TableStyle:
    return TableStyle(
        [
            ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LEFTPADDING", (0, 0), (-1, -1), 2),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]
    )


def _shorten_header(name: str) -> str:
    """Keep long train-seed ids from blowing past the column width."""
    text = str(name)
    parts = text.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "seed" and len(parts[1]) > 8:
        return f"{parts[0]} {parts[1][:8]}…"
    if text.upper().startswith("SEED ") and len(text) > 13:
        # "SEED <hash>" from the seed-scores table
        seed = text[5:].strip()
        if len(seed) > 8:
            return f"SEED {seed[:8]}…"
    return text


def _cell_paragraph(text: str, *, header: bool = False) -> Paragraph:
    style = ParagraphStyle(
        "PdfCellHeader" if header else "PdfCell",
        fontName="Helvetica-Bold" if header else "Helvetica",
        fontSize=6.5 if header else 7,
        leading=8,
        wordWrap="CJK",
    )
    return Paragraph(escape(str(text)), style)


def pdf_table(frame: pd.DataFrame) -> Table:
    """A DataFrame as a PDF table: numbers rounded, missing values left empty."""
    if frame is None or frame.empty:
        return Table(
            [[_cell_paragraph("(empty)")]],
            colWidths=[_CONTENT_WIDTH],
            style=_table_style(),
            hAlign="LEFT",
        )
    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_numeric_dtype(display[column]):
            display[column] = display[column].map(
                lambda value: "" if pd.isna(value) else f"{float(value):.4g}"
            )
        else:
            display[column] = display[column].fillna("").astype(str)
    columns = [_shorten_header(name) for name in display.columns]
    header = [_cell_paragraph(name, header=True) for name in columns]
    body = [
        [_cell_paragraph(cell) for cell in row] for row in display.values.tolist()
    ]
    ncols = max(len(columns), 1)
    # Prefer a little more room for the first (metric) column.
    if ncols == 1:
        widths = [_CONTENT_WIDTH]
    else:
        first = min(2.6 * cm, _CONTENT_WIDTH * 0.22)
        rest = (_CONTENT_WIDTH - first) / (ncols - 1)
        widths = [first] + [rest] * (ncols - 1)
    return Table(
        [header] + body,
        colWidths=widths,
        style=_table_style(),
        hAlign="LEFT",
        repeatRows=1,
    )


def _figure_image(figure: Figure, *, max_width: float, max_height: float) -> Image:
    """Rasterise a matplotlib figure so it fits inside the page area."""
    image_file = io.BytesIO()
    figure.savefig(
        image_file,
        format="png",
        dpi=140,
        facecolor=figure.get_facecolor(),
        bbox_inches="tight",
        pad_inches=0.15,
    )
    image_file.seek(0)
    with PILImage.open(image_file) as pil_image:
        width_px, height_px = pil_image.size
    width_pt = width_px * 72 / 140
    height_pt = height_px * 72 / 140
    scale = min(max_width / width_pt, max_height / height_pt, 1.0)
    image_file.seek(0)
    return Image(image_file, width=width_pt * scale, height=height_pt * scale)


def _baselines_frame(
    baselines: dict[str, dict[str, float]] | None,
    metrics: list[str],
    seed_ids: list[str],
) -> pd.DataFrame:
    """Baseline-per-seed grid as shown on Results (empty cells stay blank)."""
    baselines = baselines or {}
    rows = []
    for metric in metrics:
        row: dict[str, Any] = {"metric": metric}
        for seed_id in seed_ids:
            value = (baselines.get(metric) or {}).get(seed_id)
            row[f"seed {seed_id}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def _format_stable(value: Any) -> str:
    if value is None:
        return "—"
    if value is True:
        return "Yes"
    if value is False:
        return "No"
    return str(value)


def _format_summary_value(key: str, value: Any) -> str:
    if key == "stable":
        return _format_stable(value)
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def build_pdf(
    experiment_id: str,
    status: str,
    matrix: pd.DataFrame,
    metric: str,
    summary: dict[str, Any],
    scores_table: pd.DataFrame,
    lead_figure: Figure,
    *,
    adapter: str | None = None,
    backbone: str | None = None,
    metrics: list[str] | None = None,
    seed_ids: list[str] | None = None,
    baselines: dict[str, dict[str, float]] | None = None,
    baseline_experiment_id: str | None = None,
    comparison_table: pd.DataFrame | None = None,
    mean_d_figure: Figure | None = None,
    leads: dict[str, float] | None = None,
) -> bytes:
    """Everything the Results page shows for one run, as portrait A4 PDF bytes."""
    styles = getSampleStyleSheet()
    small = ParagraphStyle(
        "Small",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
    )
    stamped = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    metrics = list(metrics or [])
    seed_ids = list(seed_ids or [])

    stability_bits = []
    for key in ("mean", "std", "spread", "stable"):
        if key not in summary:
            continue
        stability_bits.append(
            f"<b>{escape(key)}</b>={escape(_format_summary_value(key, summary[key]))}"
        )

    baseline_source = (
        f"Baseline experiment: <b>{escape(baseline_experiment_id)}</b>"
        if baseline_experiment_id
        else "Baseline experiment: <b>None</b> (typed by hand)"
    )
    leads_line = "Claimed leads: none"
    if leads:
        leads_line = "Claimed leads: " + ", ".join(
            f"{escape(str(name))}={escape(f'{float(value):.4g}')}"
            for name, value in leads.items()
        )

    story: list[Any] = [
        Paragraph("SeedGuard — Results export", styles["Heading1"]),
        Paragraph(
            f"<b>Experiment</b>: {escape(str(experiment_id))}<br/>"
            f"<b>Status</b>: {escape(str(status))} · "
            f"<b>Adapter</b>: {escape(str(adapter or '—'))} · "
            f"<b>Backbone</b>: {escape(str(backbone or '—'))}<br/>"
            f"<b>Exported</b>: {escape(stamped)}",
            small,
        ),
        Spacer(1, 0.4 * cm),
        Paragraph(f"Seed matrix ({escape(str(metric))})", styles["Heading2"]),
        pdf_table(matrix.reset_index()),
        Spacer(1, 0.4 * cm),
        Paragraph("Stability", styles["Heading2"]),
        Paragraph(" · ".join(stability_bits) or "—", small),
        Spacer(1, 0.4 * cm),
        Paragraph("Baseline per train seed", styles["Heading2"]),
        Paragraph(baseline_source, small),
        Spacer(1, 0.15 * cm),
        pdf_table(_baselines_frame(baselines, metrics, seed_ids)),
        Spacer(1, 0.2 * cm),
        Paragraph(leads_line, small),
        Spacer(1, 0.4 * cm),
        Paragraph("Seed scores", styles["Heading2"]),
        pdf_table(scores_table),
        Paragraph("Spread = best seed minus worst seed.", small),
    ]

    # Charts on their own pages so nothing clips across a break.
    story.append(PageBreak())
    story.append(
        KeepTogether(
            [
                Paragraph("Lead vs seed spread", styles["Heading2"]),
                _figure_image(
                    lead_figure, max_width=_CONTENT_WIDTH, max_height=18 * cm
                ),
            ]
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("Mean of d with 95% CI", styles["Heading2"]))
    if mean_d_figure is None:
        story.append(
            Paragraph(
                "No mean-of-d chart: need at least two train seeds and a complete "
                "baseline row for a metric.",
                small,
            )
        )
    else:
        story.append(
            _figure_image(
                mean_d_figure, max_width=_CONTENT_WIDTH, max_height=16 * cm
            )
        )

    if comparison_table is not None and not comparison_table.empty:
        # Own page so a wide comparison table never collides with the chart.
        story.append(PageBreak())
        story.append(Paragraph("Baseline comparison", styles["Heading2"]))
        story.append(pdf_table(comparison_table))

    buffer = io.BytesIO()
    SimpleDocTemplate(
        buffer,
        pagesize=A4,
        title=f"SeedGuard Results — {experiment_id}",
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    ).build(story)
    return buffer.getvalue()
