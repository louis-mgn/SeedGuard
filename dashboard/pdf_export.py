"""The PDF export: seed matrix, stability, seed-score table and the chart."""

import io
from datetime import datetime, timezone
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
)

TABLE_STYLE = [
    ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
    ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
    ("FONTSIZE", (0, 0), (-1, -1), 8),
    ("TOPPADDING", (0, 0), (-1, -1), 5),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
]


def pdf_table(frame):
    """A DataFrame as a PDF table: numbers rounded, missing values left empty."""
    body = frame.round(4).astype(object).fillna("").values.tolist()
    return Table([list(frame.columns)] + body, style=TABLE_STYLE, hAlign="LEFT")


def build_pdf(
    experiment_id, status, matrix, metric, summary, table, figure, infer_seeds=None
):
    """Seed matrix, stability, seed scores and chart as an A4 PDF (bytes)."""
    styles = getSampleStyleSheet()
    stamped = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    stability = []
    for key in ("mean", "std", "spread", "stable"):
        value = summary.get(key)
        if isinstance(value, float):
            value = f"{value:.4g}"
        if value is not None:
            stability.append(f"{key}={value}")

    # The chart gets its own page, scaled to fill it (17 x 24 cm of text area)
    width, height = figure.get_size_inches()
    scale = min(17 * cm / width, 24 * cm / height)
    image_file = io.BytesIO()
    figure.savefig(image_file, format="png", dpi=140, facecolor=figure.get_facecolor())
    image_file.seek(0)

    story = [
        Paragraph("SeedGuard - case study export", styles["Heading1"]),
        Paragraph(
            f"<b>Experiment</b>: {escape(str(experiment_id))}<br/>"
            f"<b>Status</b>: {escape(str(status))} | <b>Exported</b>: {stamped}<br/>"
            f"<b>Infer seeds</b>: {escape(', '.join(infer_seeds)) if infer_seeds else 'all'}",
            styles["Normal"],
        ),
        Paragraph(f"Seed matrix ({escape(str(metric))})", styles["Heading2"]),
        pdf_table(matrix.reset_index()),
        Spacer(1, 1 * cm),
        Paragraph("Stability: " + ", ".join(stability), styles["Normal"]),
        Paragraph("Seed scores", styles["Heading2"]),
        pdf_table(table),
        Spacer(1, 1 * cm),
        Paragraph(
            "Std and 95% CI count each distinct checkpoint once. Spread = best seed minus worst seed.",
            styles["Normal"],
        ),
        PageBreak(),
        Image(image_file, width=width * scale, height=height * scale),
    ]

    buffer = io.BytesIO()
    title = f"SeedGuard case study - {experiment_id}"
    SimpleDocTemplate(
        buffer,
        pagesize=A4,
        title=title,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    ).build(story)
    return buffer.getvalue()
