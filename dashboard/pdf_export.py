"""The PDF export: seed matrix, stability, seed-score table and the chart."""

import io
from datetime import datetime, timezone

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Table

TABLE_STYLE = [
    ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
    ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
    ("FONTSIZE", (0, 0), (-1, -1), 8),
]


def pdf_table(frame):
    """A DataFrame as a PDF table: numbers rounded, missing values left empty."""
    body = frame.round(4).astype(object).fillna("").values.tolist()
    return Table([list(frame.columns)] + body, style=TABLE_STYLE)


def build_pdf(experiment_id, status, matrix, metric, summary, table, figure):
    """Seed matrix, stability, seed scores and chart as a landscape A4 PDF (bytes)."""
    styles = getSampleStyleSheet()
    stamped = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    stability = []
    for key in ("mean", "std", "spread", "stable"):
        value = summary.get(key)
        if isinstance(value, float):
            value = f"{value:.4g}"
        if value is not None:
            stability.append(f"{key}={value}")

    # Scale the chart to fit the page, however many metrics it has
    width, height = figure.get_size_inches()
    scale = min(24 * cm / width, 14 * cm / height)
    image_file = io.BytesIO()
    figure.savefig(image_file, format="png", dpi=140, facecolor=figure.get_facecolor())
    image_file.seek(0)

    story = [
        Paragraph("SeedGuard - case study export", styles["Heading1"]),
        Paragraph(
            f"<b>Experiment</b>: {experiment_id}<br/>"
            f"<b>Status</b>: {status} | <b>Exported</b>: {stamped}",
            styles["Normal"],
        ),
        Paragraph(f"Seed matrix ({metric})", styles["Heading2"]),
        pdf_table(matrix.reset_index()),
        Paragraph("Stability: " + ", ".join(stability), styles["Normal"]),
        Paragraph("Seed scores", styles["Heading2"]),
        pdf_table(table),
        Paragraph("Spread = best seed minus worst seed.", styles["Normal"]),
        Image(image_file, width=width * scale, height=height * scale),
    ]

    buffer = io.BytesIO()
    title = f"SeedGuard case study - {experiment_id}"
    SimpleDocTemplate(buffer, pagesize=landscape(A4), title=title).build(story)
    return buffer.getvalue()
