"""Builds a one-page PDF invoice for a placed supermarket order, using
reportlab (pure Python, no system dependencies)."""
import io
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet


def build_invoice_pdf(order_id: str, placed_at: str, address: str, items: list, total: float) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        topMargin=25 * mm, bottomMargin=25 * mm, leftMargin=20 * mm, rightMargin=20 * mm,
    )
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Cleopatra Assistant", styles["Title"]),
        Paragraph("Supermarket Order Invoice", styles["Heading2"]),
        Spacer(1, 10 * mm),
        Paragraph(f"Order #{order_id}", styles["Normal"]),
        Paragraph(f"Date: {placed_at}", styles["Normal"]),
        Paragraph(f"Deliver to: {address}", styles["Normal"]),
        Spacer(1, 8 * mm),
    ]

    rows = [["Item", "Qty", "Unit Price", "Subtotal"]]
    for item in items:
        subtotal = item["price"] * item["quantity"]
        rows.append([
            item["name"], str(item["quantity"]),
            f"${item['price']:.2f}", f"${subtotal:.2f}",
        ])
    rows.append(["", "", "Total", f"${total:.2f}"])

    table = Table(rows, colWidths=[80 * mm, 20 * mm, 35 * mm, 35 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b3a55")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("LINEABOVE", (0, -1), (-1, -1), 1, colors.HexColor("#2b3a55")),
        ("GRID", (0, 0), (-1, -2), 0.5, colors.HexColor("#dde2ee")),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, colors.HexColor("#f7f8fc")]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(table)
    story.append(Spacer(1, 10 * mm))
    story.append(Paragraph("Thank you for your order!", styles["Normal"]))

    doc.build(story)
    return buffer.getvalue()
