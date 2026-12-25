"""Create a paginated PDF from the current analysis outputs."""

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import LongTable, Paragraph, SimpleDocTemplate, TableStyle

from analyst.quality import column_profile, descriptive_statistics

INK = colors.HexColor("#18352E")
ACCENT = colors.HexColor("#086C5E")
PAPER = colors.HexColor("#EFF6F2")
MARGIN = 42


@dataclass(frozen=True)
class ReportSection:
    title: str
    table: pd.DataFrame | None = None
    notes: tuple[str, ...] = ()


@lru_cache(maxsize=1)
def _register_fonts() -> None:
    directory = Path(__file__).with_name("fonts")
    for name, filename in (("ReportSans", "DejaVuSans.ttf"), ("ReportBold", "DejaVuSans-Bold.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(directory / filename)))


def _value(value) -> str:
    if pd.isna(value):
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def build_report(
    name: str, source: pd.DataFrame, cleaned: pd.DataFrame, audit: dict[str, int],
    analyses: list[ReportSection],
) -> bytes:
    _register_fonts()
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=52, bottomMargin=50, title="AI Data Analyst | Analiz raporu",
    )
    title = ParagraphStyle("title", fontName="ReportBold", fontSize=25, leading=31, textColor=INK, spaceAfter=10)
    section = ParagraphStyle("section", fontName="ReportBold", fontSize=13, leading=18, textColor=ACCENT,
                             spaceBefore=15, spaceAfter=6, keepWithNext=True)
    body = ParagraphStyle("body", fontName="ReportSans", fontSize=9, leading=14, textColor=INK, spaceAfter=6)
    cell = ParagraphStyle("cell", parent=body, fontSize=8, leading=11, spaceAfter=0)
    header = ParagraphStyle("header", parent=cell, fontName="ReportBold", textColor=colors.white)

    def paragraph(text: str, style: ParagraphStyle) -> Paragraph:
        return Paragraph(escape(text).replace("\n", "<br/>"), style)

    def table(data: pd.DataFrame) -> LongTable:
        labels = [paragraph(str(name)[:160], header) for name in data.columns]
        values = [[paragraph(_value(value)[:240], cell) for value in row]
                  for row in data.itertuples(index=False, name=None)]
        width = (doc.width - 12) / len(labels)
        result = LongTable([labels, *values], colWidths=[width] * len(labels), repeatRows=1, hAlign="LEFT")
        result.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PAPER]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        return result

    def page(canvas, document):
        canvas.setStrokeColor(ACCENT)
        canvas.line(MARGIN, 43, A4[0] - MARGIN, 43)
        canvas.setFont("ReportSans", 8)
        canvas.setFillColor(INK)
        canvas.drawString(MARGIN, 28, "AI DATA ANALYST / v0.5")
        canvas.drawRightString(A4[0] - MARGIN, 28, f"Sayfa {document.page}")

    story = [
        paragraph("Veri analiz raporu", title),
        paragraph(name, body),
        paragraph(
            f"Kaynak {len(source)} satır · Temizlenmiş {len(cleaned)} satır · {len(cleaned.columns)} sütun"
            f" · Temizleme sonrası {int(cleaned.isna().sum().sum())} eksik hücre",
            body,
        ),
    ]
    sections = [
        ReportSection("Temizleme işlemleri", pd.DataFrame(audit.items(), columns=["İşlem", "Adet"])
                      if audit else None, () if audit else ("Temizleme kuralı seçilmedi.",)),
        ReportSection("Sütun profili", column_profile(cleaned)),
    ]
    if len(cleaned):
        summary = descriptive_statistics(cleaned)
        if not summary.empty:
            sections.append(ReportSection(
                "Betimsel istatistikler",
                summary.rename_axis("Sütun").reset_index()[["Sütun", "N", "Ortalama", "Std. sapma", "Min", "Medyan", "Maks"]],
            ))
    for item in [*sections, *analyses]:
        story.append(paragraph(item.title, section))
        for note in item.notes:
            story.append(paragraph(note, body))
        if item.table is not None and len(item.table.columns):
            data = item.table
            if data.shape[1] > 8:
                story.append(paragraph("Tabloda ilk 8 sütun gösteriliyor.", body))
                data = data.iloc[:, :8]
            story.append(table(data))
    doc.build(story, onFirstPage=page, onLaterPages=page)
    return buffer.getvalue()
