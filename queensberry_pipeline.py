# Created: 2026-03-09 10:00 -0400
# Purpose: End-to-end page-by-page pipeline for handwritten letter PDFs.
# It renders PDF pages to images, runs local multimodal transcription through
# Ollama, marks difficult/illegible pages, extracts entities and historical
# fields, groups pages into likely letters, and writes JSON/CSV outputs.

from __future__ import annotations

import argparse
import base64
import csv
import json
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Optional

import fitz  # PyMuPDF
from PIL import Image, ImageOps, ImageFilter, ImageEnhance, ImageStat
import requests

try:
    import spacy
except Exception:
    spacy = None


DEFAULT_TRANSCRIBE_PROMPT = """
You are transcribing a single handwritten historical manuscript page.

Return ONLY valid JSON with this schema:
{
  "page_summary": "1-2 sentence description of the page",
  "diplomatic_transcription": "full transcription preserving spelling, punctuation, and line breaks where possible; use [ILLEGIBLE] for unreadable words and [UNCLEAR] for uncertain words",
  "reading_confidence": 0.0,
  "legibility_label": "clear|readable|difficult|illegible",
  "reasons": ["short list of reasons for difficulty or confidence"],
  "header": {
    "date_text": "",
    "place_text": "",
    "sender_text": "",
    "recipient_text": ""
  },
  "mentions": {
    "persons": [],
    "places": [],
    "dates": [],
    "organizations": []
  }
}

Rules:
- Do not normalize spelling.
- Preserve cancellations/insertions only if obvious, otherwise ignore them.
- If the page is mostly blank, say so.
- If only part is legible, transcribe the legible part and use [ILLEGIBLE] where necessary.
- Keep output JSON-valid.
""".strip()

DEFAULT_STAGE1_PLAIN_PROMPT = """
Transcribe this handwritten historical manuscript page as accurately as possible.
Return plain text only.
Rules:
- Preserve line breaks.
- Keep uncertain words as seen; only use [ILLEGIBLE] when truly unreadable.
- Do not add commentary.
""".strip()

DEFAULT_STRUCTURED_PROMPT = """
You are extracting structured historical information from one manuscript page transcription.
Return ONLY valid JSON with this schema:
{
  "date_normalized": "YYYY-MM-DD or null",
  "sender": "",
  "recipient": "",
  "locations": [],
  "people": [],
  "organizations": [],
  "addresses": [],
  "topics": [],
  "summary": "2-3 sentence summary",
  "letter_boundary_hint": "start|middle|end|unknown"
}
""".strip()


@dataclass
class PageRecord:
    page_number: int
    image_path: str
    image_path_preprocessed: str
    page_width: int
    page_height: int
    brightness_mean: float
    brightness_stddev: float
    transcription: str
    page_summary: str
    reading_confidence: float
    legibility_label: str
    reasons: List[str]
    header: Dict[str, str]
    mentions_llm: Dict[str, List[str]]
    ner: Dict[str, List[str]]
    structured: Dict[str, Any]
    illegible_score: float
    manually_review: bool


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Transcribe handwritten manuscript PDFs page by page using Ollama.")
    p.add_argument("--pdf", required=True, help="Input PDF file")
    p.add_argument("--outdir", required=True, help="Output directory")
    p.add_argument("--dpi", type=int, default=400, help="Render DPI for page images")
    p.add_argument("--ollama-url", default="http://localhost:11434", help="Base URL for Ollama API")
    p.add_argument("--vision-model", default="qwen2.5vl:7b", help="Ollama vision model for page transcription")
    p.add_argument("--text-model", default="llama3.1:8b", help="Ollama text model for structured extraction")
    p.add_argument("--vision-timeout", type=int, default=1200, help="Ollama timeout for per-page vision calls (seconds)")
    p.add_argument("--text-timeout", type=int, default=480, help="Ollama timeout for per-page structured extraction calls (seconds)")
    p.add_argument(
        "--two-stage",
        action="store_true",
        help="Use two-stage flow: vision plain-text OCR, then text-model JSON normalization",
    )
    p.add_argument(
        "--skip-structured-llm",
        action="store_true",
        help="Skip second LLM pass and derive structured fields heuristically",
    )
    p.add_argument("--max-pages", type=int, default=None, help="Optional max number of pages to process")
    p.add_argument("--start-page", type=int, default=1, help="1-based page number to start from")
    p.add_argument("--sleep", type=float, default=0.0, help="Sleep between model calls")
    p.add_argument("--lang-model", default="en_core_web_sm", help="spaCy model name to try for NER")
    p.add_argument("--reference-json", default=None, help="Optional reference JSON file for quality comparison")
    p.add_argument("--reference-page", type=int, default=7, help="Page number to compare against reference JSON")
    p.add_argument("--overwrite", action="store_true", help="Recompute even if output exists")
    return p.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_spacy_model(model_name: str):
    if spacy is None:
        return None
    try:
        return spacy.load(model_name)
    except Exception:
        return None


def render_pdf(
    pdf_path: Path,
    image_dir: Path,
    dpi: int,
    max_pages: Optional[int] = None,
    start_page: int = 1,
) -> List[Path]:
    ensure_dir(image_dir)
    doc = fitz.open(pdf_path)
    paths: List[Path] = []
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    start_idx = max(0, start_page - 1)
    end_idx = len(doc)
    if max_pages is not None:
        end_idx = min(end_idx, start_idx + max_pages)
    for i in range(start_idx, end_idx):
        page = doc.load_page(i)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        out = image_dir / f"page_{i+1:03d}.png"
        pix.save(out)
        paths.append(out)
    doc.close()
    return paths


def preprocess_image(infile: Path, outfile: Path) -> Dict[str, float]:
    img = Image.open(infile).convert("L")
    img = ImageOps.autocontrast(img)
    img = ImageEnhance.Contrast(img).enhance(1.4)
    img = img.filter(ImageFilter.MedianFilter(size=3))

    # Light denoise / brighten while preserving ink.
    stat = ImageStat.Stat(img)
    mean = float(stat.mean[0])
    stddev = float(stat.stddev[0])

    if mean < 150:
        img = ImageEnhance.Brightness(img).enhance(1.15)
    img.save(outfile)
    return {"brightness_mean": mean, "brightness_stddev": stddev}


def image_to_base64(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_first_json(text: str) -> Dict[str, Any]:
    match = _JSON_RE.search(text)
    if not match:
        raise ValueError("No JSON object found in model response")
    return json.loads(match.group(0))


def normalize_for_similarity(text: str) -> str:
    # Normalize noisy OCR text so similarity metrics are less sensitive to punctuation.
    text = (text or "").lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9\[\] ]+", "", text)
    return text.strip()


def ollama_generate(
    base_url: str,
    model: str,
    prompt: str,
    images: Optional[List[Path]] = None,
    options: Optional[Dict[str, Any]] = None,
    timeout: int = 300,
) -> str:
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    if images:
        payload["images"] = [image_to_base64(p) for p in images]
    if options:
        payload["options"] = options
    r = requests.post(f"{base_url.rstrip('/')}/api/generate", json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    return data.get("response", "")


def safe_ollama_json(*args, retries: int = 2, **kwargs) -> Dict[str, Any]:
    last_err = None
    for attempt in range(retries + 1):
        try:
            raw = ollama_generate(*args, **kwargs)
            return extract_first_json(raw)
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to get valid JSON from Ollama: {last_err}")


def transcribe_two_stage_json(
    base_url: str,
    vision_model: str,
    text_model: str,
    preprocessed_path: Path,
    vision_timeout: int,
    text_timeout: int,
) -> Dict[str, Any]:
    # Stage 1 gets the raw transcript directly from the vision model without JSON constraints.
    raw_text = ollama_generate(
        base_url=base_url,
        model=vision_model,
        prompt=DEFAULT_STAGE1_PLAIN_PROMPT,
        images=[preprocessed_path],
        options={"temperature": 0.0},
        timeout=vision_timeout,
    ).strip()

    # Stage 2 normalizes metadata while preserving transcription exactly.
    stage2_prompt = f"""
Return ONLY valid JSON with this schema:
{{
  "page_summary": "1-2 sentence description of the page",
  "diplomatic_transcription": "exact copy of input transcription",
  "reading_confidence": 0.0,
  "legibility_label": "clear|readable|difficult|illegible",
  "reasons": ["short list of reasons for difficulty or confidence"],
  "header": {{
    "date_text": "",
    "place_text": "",
    "sender_text": "",
    "recipient_text": ""
  }},
  "mentions": {{
    "persons": [],
    "places": [],
    "dates": [],
    "organizations": []
  }}
}}

Critical rule:
- `diplomatic_transcription` must be an exact character-for-character copy of the input transcription.

INPUT TRANSCRIPTION:
<<<
{raw_text}
>>>
""".strip()
    stage2 = safe_ollama_json(
        base_url=base_url,
        model=text_model,
        prompt=stage2_prompt,
        options={"temperature": 0.0},
        timeout=text_timeout,
    )
    stage2["diplomatic_transcription"] = raw_text
    if not stage2.get("reasons"):
        stage2["reasons"] = ["two_stage_normalization"]
    return stage2


def heuristic_structured_fields(
    header: Dict[str, str],
    transcription: str,
    mentions_llm: Dict[str, List[str]],
    ner: Dict[str, List[str]],
) -> Dict[str, Any]:
    combined_people = dedupe((mentions_llm.get("persons", []) or []) + (ner.get("persons", []) or []))
    combined_places = dedupe((mentions_llm.get("places", []) or []) + (ner.get("places", []) or []))
    combined_orgs = dedupe((mentions_llm.get("organizations", []) or []) + (ner.get("organizations", []) or []))
    sender = (header.get("sender_text") or "").strip() or None
    recipient = (header.get("recipient_text") or "").strip() or None
    date_norm = normalize_date((header.get("date_text") or "").strip() or transcription[:150])
    return {
        "date_normalized": date_norm,
        "sender": sender,
        "recipient": recipient,
        "locations": combined_places,
        "people": combined_people,
        "organizations": combined_orgs,
        "addresses": [],
        "topics": [],
        "summary": "",
        "letter_boundary_hint": "unknown",
    }


def compare_against_reference(
    records: List[PageRecord],
    outdir: Path,
    reference_json_path: Optional[str],
    reference_page: int,
) -> Optional[Dict[str, Any]]:
    if not reference_json_path:
        return None

    ref_path = Path(reference_json_path)
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference JSON not found: {ref_path}")

    reference = json.loads(ref_path.read_text(encoding="utf-8"))
    idx = {r.page_number: r for r in records}
    record = idx.get(reference_page)
    if record is None:
        return None

    expected_text = str(reference.get("transcription", "")).strip()
    observed_text = record.transcription.strip()
    expected_norm = normalize_for_similarity(expected_text)
    observed_norm = normalize_for_similarity(observed_text)
    text_similarity = SequenceMatcher(None, observed_norm, expected_norm).ratio() if (observed_norm or expected_norm) else 0.0

    expected_entities = [str(e.get("text", "")).strip().lower() for e in reference.get("entities", []) if isinstance(e, dict)]
    matched_entities = [e for e in expected_entities if e and e in observed_text.lower()]

    result = {
        "reference_page": reference_page,
        "model_legibility_label": record.legibility_label,
        "model_reading_confidence": record.reading_confidence,
        "expected_legibility": reference.get("legibility"),
        "expected_confidence": reference.get("confidence_estimate"),
        "text_similarity": round(text_similarity, 4),
        "expected_chars": len(expected_text),
        "observed_chars": len(observed_text),
        "expected_entities_count": len(expected_entities),
        "matched_entities_count": len(matched_entities),
        "matched_entities": matched_entities,
        "expected_excerpt": expected_text[:320],
        "observed_excerpt": observed_text[:320],
    }
    with open(outdir / "reference_comparison.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


MONTHS = {
    "jan": "01", "january": "01",
    "feb": "02", "february": "02",
    "mar": "03", "march": "03",
    "apr": "04", "april": "04",
    "may": "05",
    "jun": "06", "june": "06",
    "jul": "07", "july": "07",
    "aug": "08", "august": "08",
    "sep": "09", "sept": "09", "september": "09",
    "oct": "10", "october": "10",
    "nov": "11", "november": "11",
    "dec": "12", "december": "12",
}


def normalize_date(text: str) -> Optional[str]:
    if not text:
        return None
    raw = text.strip().replace(",", " ")
    raw = re.sub(r"\s+", " ", raw)

    # Aug 22 1863 / Monday Aug 22 1863 / July 17 1895
    m = re.search(r"(?P<month>[A-Za-z]+)\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?\s+(?P<year>\d{4})", raw, re.I)
    if not m:
        # 6 Aug 1893
        m = re.search(r"(?P<day>\d{1,2})(?:st|nd|rd|th)?\s+(?P<month>[A-Za-z]+)\s+(?P<year>\d{4})", raw, re.I)
    if not m:
        return None
    month = MONTHS.get(m.group("month").lower())
    if not month:
        return None
    day = f"{int(m.group('day')):02d}"
    year = m.group("year")
    return f"{year}-{month}-{day}"


def simple_ner(text: str, nlp=None) -> Dict[str, List[str]]:
    out = {"persons": [], "places": [], "dates": [], "organizations": []}
    if not text:
        return out

    if nlp is not None:
        doc = nlp(text)
        for ent in doc.ents:
            label = ent.label_
            value = ent.text.strip()
            if label == "PERSON":
                out["persons"].append(value)
            elif label in {"GPE", "LOC", "FAC"}:
                out["places"].append(value)
            elif label == "DATE":
                out["dates"].append(value)
            elif label in {"ORG", "NORP"}:
                out["organizations"].append(value)

    # Historical regex fallback for headers/addresses.
    for pat in [r"\b\d{1,3}\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Street|St\.?|Road|Rd\.?|Gate|Place|House)\b"]:
        for m in re.finditer(pat, text):
            out["places"].append(m.group(0))

    deduped = {}
    for k, vals in out.items():
        seen = set()
        clean = []
        for v in vals:
            vv = re.sub(r"\s+", " ", v.strip(" ,;:."))
            if vv and vv.lower() not in seen:
                clean.append(vv)
                seen.add(vv.lower())
        deduped[k] = clean
    return deduped


def compute_illegible_score(transcription: str, reading_confidence: float, reasons: List[str]) -> float:
    txt = transcription or ""
    tokens = re.findall(r"\S+", txt)
    if not tokens:
        return 1.0
    bad = sum(1 for t in tokens if "ILLEGIBLE" in t or "UNCLEAR" in t)
    bad_ratio = bad / max(len(tokens), 1)
    short_penalty = 0.25 if len(tokens) < 20 else 0.0
    conf_penalty = max(0.0, 1.0 - float(reading_confidence or 0.0))
    reason_penalty = 0.15 if any("blank" in r.lower() or "faint" in r.lower() or "sideways" in r.lower() for r in reasons) else 0.0
    score = min(1.0, 0.55 * bad_ratio + 0.25 * conf_penalty + short_penalty + reason_penalty)
    return round(score, 4)


def manual_review_flag(label: str, illegible_score: float) -> bool:
    return label in {"difficult", "illegible"} or illegible_score >= 0.45


def page_to_record(
    page_number: int,
    image_path: Path,
    preprocessed_path: Path,
    base_url: str,
    vision_model: str,
    text_model: str,
    vision_timeout: int,
    text_timeout: int,
    two_stage: bool,
    skip_structured_llm: bool,
    nlp=None,
) -> PageRecord:
    page_img = Image.open(preprocessed_path)
    width, height = page_img.size
    stat = ImageStat.Stat(page_img)
    brightness_mean = float(stat.mean[0])
    brightness_stddev = float(stat.stddev[0])

    if two_stage:
        transcribed = transcribe_two_stage_json(
            base_url=base_url,
            vision_model=vision_model,
            text_model=text_model,
            preprocessed_path=preprocessed_path,
            vision_timeout=vision_timeout,
            text_timeout=text_timeout,
        )
    else:
        transcribed = safe_ollama_json(
            base_url=base_url,
            model=vision_model,
            prompt=DEFAULT_TRANSCRIBE_PROMPT,
            images=[preprocessed_path],
            options={"temperature": 0.0},
            timeout=vision_timeout,
        )

    transcription = transcribed.get("diplomatic_transcription", "").strip()
    page_summary = transcribed.get("page_summary", "")
    reading_confidence = float(transcribed.get("reading_confidence", 0.0) or 0.0)
    legibility_label = transcribed.get("legibility_label", "unknown")
    reasons = transcribed.get("reasons", []) or []
    header = transcribed.get("header", {}) or {}
    mentions_llm = transcribed.get("mentions", {}) or {}

    ner = simple_ner(transcription, nlp=nlp)

    structured_input = {
        "header": header,
        "transcription": transcription,
        "mentions_llm": mentions_llm,
        "ner": ner,
    }
    if skip_structured_llm:
        structured = heuristic_structured_fields(
            header=header,
            transcription=transcription,
            mentions_llm=mentions_llm,
            ner=ner,
        )
    else:
        structured = safe_ollama_json(
            base_url=base_url,
            model=text_model,
            prompt=DEFAULT_STRUCTURED_PROMPT + "\n\nINPUT:\n" + json.dumps(structured_input, ensure_ascii=False),
            options={"temperature": 0.0},
            timeout=text_timeout,
        )

    if not structured.get("date_normalized"):
        structured["date_normalized"] = normalize_date(header.get("date_text", "") or transcription[:150])

    illegible_score = compute_illegible_score(transcription, reading_confidence, reasons)
    manually_review = manual_review_flag(legibility_label, illegible_score)

    return PageRecord(
        page_number=page_number,
        image_path=str(image_path),
        image_path_preprocessed=str(preprocessed_path),
        page_width=width,
        page_height=height,
        brightness_mean=brightness_mean,
        brightness_stddev=brightness_stddev,
        transcription=transcription,
        page_summary=page_summary,
        reading_confidence=reading_confidence,
        legibility_label=legibility_label,
        reasons=reasons,
        header=header,
        mentions_llm=mentions_llm,
        ner=ner,
        structured=structured,
        illegible_score=illegible_score,
        manually_review=manually_review,
    )


def likely_letter_start(record: PageRecord) -> bool:
    txt = (record.transcription or "")[:300].lower()
    if record.structured.get("letter_boundary_hint") == "start":
        return True
    markers = ["dear ", "my dear ", "madam", "sir", "dear rosebery"]
    return any(m in txt for m in markers)


def likely_letter_end(record: PageRecord) -> bool:
    txt = (record.transcription or "")[-400:].lower()
    if record.structured.get("letter_boundary_hint") == "end":
        return True
    end_markers = ["yours faithfully", "yours truly", "i remain", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    return any(m in txt for m in end_markers)


def group_letters(records: List[PageRecord]) -> List[Dict[str, Any]]:
    letters: List[Dict[str, Any]] = []
    current: List[PageRecord] = []
    letter_id = 1

    for rec in records:
        if not current:
            current = [rec]
            continue

        new_start = likely_letter_start(rec)
        prev_end = likely_letter_end(current[-1])
        date_jump = False
        d1 = current[-1].structured.get("date_normalized")
        d2 = rec.structured.get("date_normalized")
        if d1 and d2 and d1 != d2:
            date_jump = True

        if new_start and (prev_end or date_jump or len(current) >= 8):
            letters.append(build_letter_record(letter_id, current))
            letter_id += 1
            current = [rec]
        else:
            current.append(rec)

    if current:
        letters.append(build_letter_record(letter_id, current))
    return letters


def build_letter_record(letter_id: int, pages: List[PageRecord]) -> Dict[str, Any]:
    text = "\n\n".join(p.transcription for p in pages if p.transcription)
    date_candidates = [p.structured.get("date_normalized") for p in pages if p.structured.get("date_normalized")]
    senders = [p.structured.get("sender") for p in pages if p.structured.get("sender")]
    recipients = [p.structured.get("recipient") for p in pages if p.structured.get("recipient")]
    locations = []
    people = []
    orgs = []
    for p in pages:
        locations.extend(p.structured.get("locations", []))
        people.extend(p.structured.get("people", []))
        orgs.extend(p.structured.get("organizations", []))
    return {
        "letter_id": f"letter_{letter_id:03d}",
        "pages": [p.page_number for p in pages],
        "page_start": pages[0].page_number,
        "page_end": pages[-1].page_number,
        "date_normalized": date_candidates[0] if date_candidates else None,
        "sender": first_nonempty(senders),
        "recipient": first_nonempty(recipients),
        "locations": dedupe(locations),
        "people": dedupe(people),
        "organizations": dedupe(orgs),
        "has_review_pages": any(p.manually_review for p in pages),
        "review_pages": [p.page_number for p in pages if p.manually_review],
        "combined_transcription": text,
    }


def first_nonempty(values: Iterable[Optional[str]]) -> Optional[str]:
    for v in values:
        if v and str(v).strip():
            return str(v).strip()
    return None


def dedupe(values: Iterable[str]) -> List[str]:
    out = []
    seen = set()
    for v in values:
        vv = re.sub(r"\s+", " ", str(v).strip(" ,;:."))
        if vv and vv.lower() not in seen:
            out.append(vv)
            seen.add(vv.lower())
    return out


def write_page_outputs(records: List[PageRecord], outdir: Path) -> None:
    page_json_dir = outdir / "page_json"
    ensure_dir(page_json_dir)
    for rec in records:
        with open(page_json_dir / f"page_{rec.page_number:03d}.json", "w", encoding="utf-8") as f:
            json.dump(asdict(rec), f, ensure_ascii=False, indent=2)

    with open(outdir / "page_index.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "page_number", "image_path", "legibility_label", "reading_confidence",
            "illegible_score", "manually_review", "date_normalized",
            "sender", "recipient", "summary"
        ])
        for rec in records:
            writer.writerow([
                rec.page_number,
                rec.image_path,
                rec.legibility_label,
                rec.reading_confidence,
                rec.illegible_score,
                rec.manually_review,
                rec.structured.get("date_normalized"),
                rec.structured.get("sender"),
                rec.structured.get("recipient"),
                rec.page_summary,
            ])

    with open(outdir / "all_pages.json", "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in records], f, ensure_ascii=False, indent=2)

    with open(outdir / "transcriptions.txt", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(f"\n===== PAGE {rec.page_number:03d} =====\n")
            f.write(rec.transcription or "")
            f.write("\n")


def write_letter_outputs(letters: List[Dict[str, Any]], outdir: Path) -> None:
    letters_dir = outdir / "letters"
    ensure_dir(letters_dir)
    for letter in letters:
        with open(letters_dir / f"{letter['letter_id']}.json", "w", encoding="utf-8") as f:
            json.dump(letter, f, ensure_ascii=False, indent=2)

    with open(outdir / "letters_index.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "letter_id", "page_start", "page_end", "date_normalized", "sender",
            "recipient", "has_review_pages", "review_pages"
        ])
        for letter in letters:
            writer.writerow([
                letter["letter_id"],
                letter["page_start"],
                letter["page_end"],
                letter.get("date_normalized"),
                letter.get("sender"),
                letter.get("recipient"),
                letter.get("has_review_pages"),
                ";".join(str(p) for p in letter.get("review_pages", [])),
            ])


def main() -> None:
    args = parse_args()
    pdf_path = Path(args.pdf)
    outdir = Path(args.outdir)
    image_dir = outdir / "images"
    prep_dir = outdir / "images_preprocessed"
    ensure_dir(outdir)
    ensure_dir(image_dir)
    ensure_dir(prep_dir)

    print(f"[1/5] Rendering PDF: {pdf_path}")
    image_paths = render_pdf(pdf_path, image_dir, args.dpi, args.max_pages, args.start_page)
    print(f"Rendered {len(image_paths)} page images")

    print("[2/5] Preprocessing images")
    preprocessed_paths: List[Path] = []
    for img_path in image_paths:
        out = prep_dir / img_path.name
        preprocess_image(img_path, out)
        preprocessed_paths.append(out)

    print("[3/5] Loading NER model")
    nlp = load_spacy_model(args.lang_model)
    if nlp is None:
        print("spaCy model unavailable, using regex fallback only")

    print("[4/5] Transcribing and extracting page data")
    records: List[PageRecord] = []
    for img, prep in zip(image_paths, preprocessed_paths):
        page_number = int(img.stem.split("_")[1])
        page_json = outdir / "page_json" / f"page_{page_number:03d}.json"
        if page_json.exists() and not args.overwrite:
            with open(page_json, "r", encoding="utf-8") as f:
                records.append(PageRecord(**json.load(f)))
            print(f"  page {page_number:03d}: loaded cached result")
            continue
        print(f"  page {page_number:03d}: transcribing")
        rec = page_to_record(
            page_number=page_number,
            image_path=img,
            preprocessed_path=prep,
            base_url=args.ollama_url,
            vision_model=args.vision_model,
            text_model=args.text_model,
            vision_timeout=args.vision_timeout,
            text_timeout=args.text_timeout,
            two_stage=args.two_stage,
            skip_structured_llm=args.skip_structured_llm,
            nlp=nlp,
        )
        records.append(rec)
        ensure_dir(outdir / "page_json")
        with open(page_json, "w", encoding="utf-8") as f:
            json.dump(asdict(rec), f, ensure_ascii=False, indent=2)
        if args.sleep:
            time.sleep(args.sleep)

    print("[5/5] Grouping pages into letters and writing outputs")
    records = sorted(records, key=lambda r: r.page_number)
    letters = group_letters(records)
    write_page_outputs(records, outdir)
    write_letter_outputs(letters, outdir)
    reference_comparison = compare_against_reference(
        records=records,
        outdir=outdir,
        reference_json_path=args.reference_json,
        reference_page=args.reference_page,
    )

    review_pages = [r.page_number for r in records if r.manually_review]
    manifest = {
        "pdf": str(pdf_path),
        "page_count": len(records),
        "review_pages": review_pages,
        "review_page_count": len(review_pages),
        "letter_count": len(letters),
        "vision_model": args.vision_model,
        "text_model": args.text_model,
        "skip_structured_llm": args.skip_structured_llm,
        "two_stage": args.two_stage,
        "vision_timeout": args.vision_timeout,
        "text_timeout": args.text_timeout,
        "dpi": args.dpi,
        "start_page": args.start_page,
        "reference_json": args.reference_json,
        "reference_page": args.reference_page,
        "reference_compared": bool(reference_comparison),
    }
    with open(outdir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("Done")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
