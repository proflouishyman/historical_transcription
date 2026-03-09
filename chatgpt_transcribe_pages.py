#!/usr/bin/env python3
"""
Quick OpenAI API transcription runner for handwritten PDF pages.

Reads API key from api_key.txt in project root by default, renders pages, and
writes per-page JSON plus a combined transcript file.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import fitz  # PyMuPDF
from openai import OpenAI
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


TRANSCRIBE_PROMPT = """
You are transcribing a single handwritten historical manuscript page.
Return ONLY valid JSON with this exact schema:
{
  "transcription": "full text transcription; preserve line breaks where possible; use [ILLEGIBLE] only when truly unreadable",
  "legibility": "clear|readable|difficult|illegible",
  "confidence_estimate": 0.0,
  "manually_review": false,
  "illegible_score": 0.0,
  "summary": "1-2 sentence summary"
}

Rules:
- Do not invent text.
- Ignore printed stamps/labels if they are not part of the handwritten body.
- Keep original spelling where possible.
""".strip()


JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Submit PDF manuscript pages to ChatGPT vision via OpenAI API.")
    p.add_argument("--pdf", default="QUEENSBERRY LETTERS (Nat. Lib. Scotland).pdf", help="Input PDF file")
    p.add_argument("--outdir", default="chatgpt_ocr_output", help="Output directory")
    p.add_argument(
        "--api-key-file",
        default="/Users/louishyman/coding/api_key.txt",
        help="Path to text file containing OpenAI API key",
    )
    p.add_argument("--model", default="gpt-5", help="Model name (default: gpt-5)")
    p.add_argument("--dpi", type=int, default=400, help="PDF render DPI")
    p.add_argument("--start-page", type=int, default=1, help="1-based start page")
    p.add_argument("--max-pages", type=int, default=None, help="Optional number of pages to process")
    p.add_argument("--sleep", type=float, default=0.3, help="Sleep between API calls in seconds")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing page JSON files")
    return p.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_api_key(path: Path) -> str:
    # Keep key loading simple: single token in a local text file.
    key = path.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(f"API key file is empty: {path}")
    return key


def render_pdf(pdf_path: Path, image_dir: Path, dpi: int, start_page: int, max_pages: Optional[int]) -> List[Path]:
    ensure_dir(image_dir)
    doc = fitz.open(pdf_path)
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    start_idx = max(0, start_page - 1)
    end_idx = len(doc) if max_pages is None else min(len(doc), start_idx + max_pages)
    outputs: List[Path] = []
    for idx in range(start_idx, end_idx):
        page = doc.load_page(idx)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        out = image_dir / f"page_{idx+1:03d}.png"
        pix.save(out)
        outputs.append(out)
    doc.close()
    return outputs


def preprocess_image(src: Path, dst: Path) -> None:
    # Light cleanup improves readability for vision models on faded cursive pages.
    img = Image.open(src).convert("L")
    img = ImageOps.autocontrast(img)
    img = ImageEnhance.Contrast(img).enhance(1.4)
    img = img.filter(ImageFilter.MedianFilter(size=3))
    img.save(dst)


def image_data_url(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:image/png;base64,{data}"


def extract_json(text: str) -> Dict[str, Any]:
    match = JSON_RE.search(text or "")
    if not match:
        raise ValueError("No JSON object found in model response.")
    return json.loads(match.group(0))


def transcribe_page(client: OpenAI, model: str, image_path: Path) -> Dict[str, Any]:
    resp = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": TRANSCRIBE_PROMPT},
                    {"type": "input_image", "image_url": image_data_url(image_path)},
                ],
            }
        ],
    )
    return extract_json(resp.output_text)


def main() -> None:
    args = parse_args()
    pdf_path = Path(args.pdf)
    outdir = Path(args.outdir)
    image_dir = outdir / "images"
    prep_dir = outdir / "images_preprocessed"
    page_json_dir = outdir / "page_json"
    ensure_dir(outdir)
    ensure_dir(image_dir)
    ensure_dir(prep_dir)
    ensure_dir(page_json_dir)

    api_key = read_api_key(Path(args.api_key_file))
    client = OpenAI(api_key=api_key)

    print(f"[1/4] Rendering pages from {pdf_path}")
    page_images = render_pdf(pdf_path, image_dir, args.dpi, args.start_page, args.max_pages)
    print(f"Rendered {len(page_images)} pages")

    print("[2/4] Preprocessing images")
    prep_images: List[Path] = []
    for img in page_images:
        dst = prep_dir / img.name
        preprocess_image(img, dst)
        prep_images.append(dst)

    print("[3/4] Transcribing with OpenAI")
    records: List[Dict[str, Any]] = []
    for prep in prep_images:
        page_num = int(prep.stem.split("_")[1])
        out_json = page_json_dir / f"page_{page_num:03d}.json"
        if out_json.exists() and not args.overwrite:
            records.append(json.loads(out_json.read_text(encoding="utf-8")))
            print(f"  page {page_num:03d}: cached")
            continue
        print(f"  page {page_num:03d}: requesting {args.model}")
        result = transcribe_page(client, args.model, prep)
        record = {
            "page": page_num,
            "image_file": prep.name,
            "transcription": result.get("transcription", "").strip(),
            "legibility": result.get("legibility", "unknown"),
            "confidence_estimate": result.get("confidence_estimate", 0.0),
            "manually_review": bool(result.get("manually_review", False)),
            "illegible_score": result.get("illegible_score", 0.0),
            "summary": result.get("summary", ""),
            "model": args.model,
        }
        out_json.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        records.append(record)
        if args.sleep:
            time.sleep(args.sleep)

    records.sort(key=lambda r: r["page"])
    print("[4/4] Writing aggregate outputs")
    (outdir / "all_pages.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(outdir / "transcriptions.txt", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(f"\n===== PAGE {rec['page']:03d} =====\n")
            f.write(rec.get("transcription", ""))
            f.write("\n")
    manifest = {
        "pdf": str(pdf_path),
        "model": args.model,
        "page_count": len(records),
        "start_page": args.start_page,
        "max_pages": args.max_pages,
        "dpi": args.dpi,
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Done")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
