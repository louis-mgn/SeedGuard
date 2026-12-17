"""Build a downloadable PDF of the Results case-study view."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from dashboard.graphs import (
    case_table_dataframe,
    comparison_dataframe,
    plot_lead_vs_spread,
)


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _dataframe_table(frame: pd.DataFrame, col_widths: list[float] | None = None):
    """ReportLab table from a display DataFrame (index included when named)."""
    if frame.empty:
        return Paragraph("(empty)", getSampleStyleSheet()["Normal"])

    display = frame.reset_index() if frame.index.name is not None else frame.copy()
    if frame.index.name is None and not isinstance(frame.index, pd.RangeIndex):
        display = frame.reset_index()
    header = [_format_cell(column) for column in display.columns]
    body = [
        [_format_cell(value) for value in row]
        for row in display.itertuples(index=False, name=None)
    ]
    table = Table([header, *body], colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263238")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#90a4ae")),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, colors.HexColor("#eceff1")],
                ),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _chart_image(
    payload: dict[str, Any],
    *,
    max_width: float,
    theme: str = "dark",
) -> Image:
    figure = plot_lead_vs_spread(payload, theme=theme)
    buffer = io.BytesIO()
    figure.savefig(
        buffer,
        format="png",
        dpi=140,
        bbox_inches="tight",
        facecolor=figure.get_facecolor(),
    )
    plt.close(figure)
    buffer.seek(0)
    image = Image(buffer)
    image._restrictSize(max_width, 14 * cm)
    return image


def build_case_study_pdf(
    *,
    experiment_id: str,
    status: str | None,
    case_table: dict[str, Any],
    lead_vs_spread: dict[str, Any],
    seed_matrix: pd.DataFrame | None = None,
    stability: dict[str, Any] | None = None,
    metric: str | None = None,
    theme: str = "dark",
) -> bytes:
    """Return PDF bytes for the case-study tables + lead-vs-spread chart."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        leftMargin=1.4 * cm,
        rightMargin=1.4 * cm,
        topMargin=1.2 * cm,
        bottomMargin=1.2 * cm,
        title=f"SeedGuard case study — {experiment_id}",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CaseTitle",
        parent=styles["Heading1"],
        alignment=TA_CENTER,
        fontSize=16,
        spaceAfter=8,
    )
    heading_style = ParagraphStyle(
        "CaseHeading",
        parent=styles["Heading2"],
        alignment=TA_LEFT,
        fontSize=12,
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "CaseBody",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
    )

    stamped = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    story: list[Any] = [
        Paragraph("SeedGuard — case study export", title_style),
        Paragraph(
            f"<b>Experiment</b>: {experiment_id}<br/>"
            f"<b>Status</b>: {status or 'unknown'} &nbsp;|&nbsp; "
            f"<b>Exported</b>: {stamped}",
            body_style,
        ),
        Spacer(1, 0.4 * cm),
    ]

    if seed_matrix is not None and not seed_matrix.empty:
        matrix_title = f"Seed matrix ({metric})" if metric else "Seed matrix"
        story.append(Paragraph(matrix_title, heading_style))
        story.append(_dataframe_table(seed_matrix))
        if stability:
            bits = []
            for key in ("mean", "std", "spread", "stable"):
                if key in stability and stability[key] is not None:
                    value = stability[key]
                    if isinstance(value, float):
                        bits.append(f"{key}={value:.4g}")
                    else:
                        bits.append(f"{key}={value}")
            if bits:
                story.append(Spacer(1, 0.2 * cm))
                story.append(Paragraph("Stability: " + ", ".join(bits), body_style))
        story.append(Spacer(1, 0.5 * cm))

    story.append(Paragraph(case_table.get("title") or "Seed scores", heading_style))
    case_frame = case_table_dataframe(case_table)
    # Drop helper highlight columns if they leaked into the frame (they don't —
    # case_table_dataframe only keeps declared columns).
    story.append(_dataframe_table(case_frame))
    caption = case_table.get("caption")
    if caption:
        story.append(Spacer(1, 0.15 * cm))
        story.append(Paragraph(caption, body_style))

    story.append(Spacer(1, 0.6 * cm))
    story.append(
        Paragraph(
            lead_vs_spread.get("title") or "Seed noise next to the claimed lead",
            heading_style,
        )
    )
    if lead_vs_spread.get("labels"):
        story.append(_chart_image(lead_vs_spread, max_width=24 * cm, theme=theme))
    else:
        story.append(Paragraph("No chart data for this experiment.", body_style))

    compared = comparison_dataframe(lead_vs_spread)
    if not compared.empty:
        story.append(Spacer(1, 0.4 * cm))
        story.append(Paragraph("Baseline comparison", heading_style))
        for key in ("r_caption", "paired_caption"):
            text = lead_vs_spread.get(key)
            if text:
                story.append(Paragraph(text, body_style))
        story.append(_dataframe_table(compared))

    doc.build(story)
    return buffer.getvalue()
