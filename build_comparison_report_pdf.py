#!/usr/bin/env python3
"""
Build a polished PDF report for page-by-page transcription comparison.

Each manuscript page section includes:
- a small thumbnail image
- per-approach summary
- per-approach transcription
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create PDF comparison report from transcription outputs.")
    p.add_argument("--chatgpt-dir", default="chatgpt_ocr_output", help="ChatGPT output directory")
    p.add_argument("--local-dir", default="llm_ocr_full_qwen32b_two_stage_merged", help="Local model output directory")
    p.add_argument("--outdir", default="output/pdf", help="Final PDF output directory")
    p.add_argument("--tmpdir", default="tmp/pdfs", help="Temp workspace for thumbnail images")
    p.add_argument("--outfile", default="transcription_comparison_report.pdf", help="Output PDF filename")
    return p.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_page_jsons(page_json_dir: Path) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for page_json in sorted(page_json_dir.glob("page_*.json")):
        page_no = int(page_json.stem.split("_")[1])
        out[page_no] = json.loads(page_json.read_text(encoding="utf-8"))
    return out


def get_text_preview(text: str, limit: int = 220) -> str:
    # Keep compact fallback summaries readable when source summary is missing.
    flat = " ".join((text or "").split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 3].rstrip() + "..."


def get_chatgpt_fields(record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "summary": record.get("summary") or get_text_preview(record.get("transcription", "")),
        "transcription": record.get("transcription", ""),
        "legibility": record.get("legibility", "unknown"),
        "confidence": record.get("confidence_estimate", 0.0),
    }


def get_local_fields(record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "summary": record.get("page_summary") or get_text_preview(record.get("transcription", "")),
        "transcription": record.get("transcription", ""),
        "legibility": record.get("legibility_label", "unknown"),
        "confidence": record.get("reading_confidence", 0.0),
    }


def make_thumbnail(src_img: Path, dst_img: Path, max_width_px: int = 460) -> Path:
    ensure_dir(dst_img.parent)
    if dst_img.exists():
        return dst_img
    with Image.open(src_img) as im:
        im = im.convert("RGB")
        ratio = max_width_px / float(im.width)
        new_h = int(im.height * ratio)
        resized = im.resize((max_width_px, new_h))
        resized.save(dst_img, format="JPEG", quality=86, optimize=True)
    return dst_img


def safe_para(text: str) -> str:
    # Escape XML chars and preserve source line breaks for report readability.
    return escape(text or "").replace("\n", "<br/>")


def footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#BFC4CC"))
    canvas.setLineWidth(0.4)
    canvas.line(doc.leftMargin, 0.6 * inch, LETTER[0] - doc.rightMargin, 0.6 * inch)
    canvas.setFillColor(colors.HexColor("#6B7280"))
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(LETTER[0] - doc.rightMargin, 0.4 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_report(
    chatgpt_pages: Dict[int, Dict[str, Any]],
    local_pages: Dict[int, Dict[str, Any]],
    chatgpt_image_dir: Path,
    thumb_dir: Path,
    out_pdf: Path,
) -> None:
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=24,
        leading=28,
        textColor=colors.HexColor("#0F172A"),
    )
    subtitle_style = ParagraphStyle(
        "SubTitleCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#334155"),
    )
    section_title_style = ParagraphStyle(
        "SectionTitle",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=16,
        textColor=colors.HexColor("#111827"),
        spaceAfter=8,
    )
    meta_style = ParagraphStyle(
        "MetaText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#111827"),
    )
    summary_style = ParagraphStyle(
        "SummaryText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=13,
        textColor=colors.HexColor("#1F2937"),
    )
    transcript_style = ParagraphStyle(
        "TranscriptText",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=8.2,
        leading=10.5,
        textColor=colors.HexColor("#111827"),
    )
    approach_head_style = ParagraphStyle(
        "ApproachHead",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=12,
        textColor=colors.white,
    )

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=LETTER,
        leftMargin=0.62 * inch,
        rightMargin=0.62 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.75 * inch,
    )
    elements: List[Any] = []

    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    elements.append(Paragraph("Historical Transcription Comparison Report", title_style))
    elements.append(Spacer(1, 0.12 * inch))
    elements.append(
        Paragraph(
            (
                "Approaches compared: ChatGPT API (gpt-5) vs Local LLM pipeline "
                "(qwen2.5vl:32b with gpt-oss normalization).<br/>"
                f"Generated: {ts}"
            ),
            subtitle_style,
        )
    )
    elements.append(Spacer(1, 0.18 * inch))
    legend = Table(
        [
            ["Color Key", "ChatGPT API", "Local LLM"],
            ["Approach Header", "", ""],
        ],
        colWidths=[1.35 * inch, 2.4 * inch, 2.4 * inch],
    )
    legend.setStyle(
        TableStyle(
            [
                ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9),
                ("FONT", (0, 1), (-1, 1), "Helvetica", 9),
                ("BACKGROUND", (1, 1), (1, 1), colors.HexColor("#3B82F6")),
                ("BACKGROUND", (2, 1), (2, 1), colors.HexColor("#10B981")),
                ("TEXTCOLOR", (1, 1), (-1, 1), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    elements.append(legend)
    elements.append(PageBreak())

    all_pages = sorted(set(chatgpt_pages.keys()) | set(local_pages.keys()))
    for idx, page_no in enumerate(all_pages):
        if idx > 0:
            elements.append(PageBreak())

        elements.append(Paragraph(f"Manuscript Page {page_no:03d}", section_title_style))
        elements.append(HRFlowable(color=colors.HexColor("#CBD5E1"), thickness=0.7, width="100%"))
        elements.append(Spacer(1, 0.08 * inch))

        image_path = chatgpt_image_dir / f"page_{page_no:03d}.png"
        thumb = None
        if image_path.exists():
            thumb = make_thumbnail(image_path, thumb_dir / f"thumb_{page_no:03d}.jpg")

        chat = get_chatgpt_fields(chatgpt_pages.get(page_no, {})) if page_no in chatgpt_pages else None
        local = get_local_fields(local_pages.get(page_no, {})) if page_no in local_pages else None

        meta_rows = [
            [Paragraph("<b>Approach</b>", meta_style), Paragraph("<b>Legibility</b>", meta_style), Paragraph("<b>Confidence</b>", meta_style)],
            [
                Paragraph("ChatGPT API", meta_style),
                Paragraph(str(chat["legibility"]) if chat else "-", meta_style),
                Paragraph(f"{float(chat['confidence']):.2f}" if chat else "-", meta_style),
            ],
            [
                Paragraph("Local LLM", meta_style),
                Paragraph(str(local["legibility"]) if local else "-", meta_style),
                Paragraph(f"{float(local['confidence']):.2f}" if local else "-", meta_style),
            ],
        ]
        meta_table = Table(meta_rows, colWidths=[1.4 * inch, 1.1 * inch, 1.1 * inch])
        meta_table.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )

        if thumb is not None:
            rl_img = RLImage(str(thumb), width=2.2 * inch, height=2.2 * inch * (3256 / 2078))
            header_table = Table([[rl_img, meta_table]], colWidths=[2.4 * inch, 3.8 * inch])
        else:
            header_table = Table([[Paragraph("Image unavailable", meta_style), meta_table]], colWidths=[2.4 * inch, 3.8 * inch])
        header_table.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 2),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ]
            )
        )
        elements.append(header_table)
        elements.append(Spacer(1, 0.12 * inch))

        approach_specs = [
            ("ChatGPT API (gpt-5)", colors.HexColor("#3B82F6"), chat),
            ("Local LLM (qwen2.5vl:32b + gpt-oss)", colors.HexColor("#10B981"), local),
        ]
        for name, color, fields in approach_specs:
            head = Table([[Paragraph(name, approach_head_style)]], colWidths=[doc.width])
            head.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (0, 0), color),
                        ("LEFTPADDING", (0, 0), (0, 0), 8),
                        ("RIGHTPADDING", (0, 0), (0, 0), 8),
                        ("TOPPADDING", (0, 0), (0, 0), 5),
                        ("BOTTOMPADDING", (0, 0), (0, 0), 5),
                    ]
                )
            )
            elements.append(head)
            elements.append(Spacer(1, 0.04 * inch))

            if fields is None:
                elements.append(Paragraph("<b>Summary:</b> No output for this page.", summary_style))
                elements.append(Spacer(1, 0.08 * inch))
                continue

            elements.append(Paragraph(f"<b>Summary:</b> {safe_para(str(fields['summary']))}", summary_style))
            elements.append(Spacer(1, 0.05 * inch))
            elements.append(Paragraph("<b>Transcription:</b>", summary_style))
            elements.append(Spacer(1, 0.02 * inch))
            elements.append(Paragraph(safe_para(str(fields["transcription"])), transcript_style))
            elements.append(Spacer(1, 0.12 * inch))

    doc.build(elements, onFirstPage=footer, onLaterPages=footer)


def main() -> None:
    args = parse_args()
    chatgpt_dir = Path(args.chatgpt_dir)
    local_dir = Path(args.local_dir)
    outdir = Path(args.outdir)
    tmpdir = Path(args.tmpdir)
    thumb_dir = tmpdir / "thumbs"
    out_pdf = outdir / args.outfile

    ensure_dir(outdir)
    ensure_dir(tmpdir)
    ensure_dir(thumb_dir)

    chatgpt_pages = load_page_jsons(chatgpt_dir / "page_json")
    local_pages = load_page_jsons(local_dir / "page_json")
    build_report(chatgpt_pages, local_pages, chatgpt_dir / "images", thumb_dir, out_pdf)

    print(f"Wrote PDF: {out_pdf}")
    print(f"ChatGPT pages: {len(chatgpt_pages)}")
    print(f"Local pages: {len(local_pages)}")


if __name__ == "__main__":
    main()
