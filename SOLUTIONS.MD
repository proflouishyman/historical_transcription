# SOLUTIONS

## 2026-03-09 - Pipeline stability, fallback OCR, and baseline comparison

### Problem
The initial `queensberry_pipeline.py` assumed an Ollama-only flow and a specific text model (`qwen2.5:14b`) that may not exist locally. Full runs can stall or become impractically slow, and there was no built-in cross-check against an independent OCR pass for legible pages.

### Solution
- Added configurable OCR engine support: `--ocr-engine ollama|tesseract`.
- Changed default text model to a commonly available local model: `llama3.1:8b`.
- Added `--skip-structured-llm` to keep outputs schema-consistent while enabling a fast heuristic structured extraction path.
- Added per-page Ollama failure fallback to Tesseract, preserving run continuity.
- Added OCR comparison outputs for selected pages:
  - `ocr_comparison.json`
  - `ocr_comparison.csv`
- Comparison is intentionally independent from pipeline OCR settings by using raw page images and a different Tesseract page segmentation mode (`--psm 11`) than the primary fallback transcription (`--psm 6`).

### Contract consistency
The existing `PageRecord` contract and output artifacts (`page_json`, `all_pages.json`, `page_index.csv`, `letters`, `manifest.json`) are preserved. New comparison files are additive only.

### Notes to avoid regressions
- If running full-page Ollama HTR, expect significantly longer runtime than Tesseract fallback.
- Keep `--compare-pages` focused on legible pages for meaningful calibration checks.
- If the spaCy model is unavailable, NER gracefully falls back to regex/heuristics.

## 2026-03-09 - Enforced LLM-only OCR and added two-stage normalization mode

### Problem
The prior pipeline included Tesseract fallback/comparison paths, which conflicted with the quality-first requirement to use only LLM vision models (local or ChatGPT). It also constrained transcription in a single JSON pass, which can hurt OCR fidelity on difficult cursive pages.

### Solution
- Removed active Tesseract-based paths from the transcription workflow.
- Added strict LLM-only execution with configurable high timeouts for large models.
- Added optional `--two-stage` mode:
  - Stage 1: vision model outputs plain-text transcription.
  - Stage 2: text model (`gpt-oss:20b` or similar) normalizes metadata/JSON while preserving transcription exactly.
- Added reference comparison support against a provided page-level gold JSON (`--reference-json`, `--reference-page`) and writes `reference_comparison.json`.

### Contract consistency
`PageRecord` and main output artifacts remain consistent (`page_json`, `all_pages.json`, `page_index.csv`, `letters`, `manifest.json`). Two-stage mode is an internal OCR strategy switch; output schema is unchanged.

### Notes
- `qwen3.5:35b` repeatedly timed out on image OCR requests in this environment.
- Current strongest responsive OCR model on page 7 among tested installed models is `qwen2.5vl:7b` with prompt tuning.
- `qwen2.5vl:32b` is being pulled for higher-quality testing.

## 2026-03-09 - Added ChatGPT API submission script

### Problem
Needed a quick way to submit the manuscript pages to ChatGPT via API using an API key stored outside the git repo.

### Solution
- Added `chatgpt_transcribe_pages.py` for OpenAI Responses API vision transcription.
- Script reads API key from an external file path, now defaulting to:
  `/Users/louishyman/coding/api_key.txt`
- Outputs per-page JSON, `all_pages.json`, `transcriptions.txt`, and `manifest.json`.

### Contract consistency
Outputs are stable page-level JSON records with legibility/confidence/transcription fields and an aggregate manifest.

## 2026-03-09 - Added polished PDF comparison report generator

### Problem
Needed an easy way to compare outputs across approaches page-by-page, with manuscript image context and both summary/transcription text in one readable artifact.

### Solution
- Added `build_comparison_report_pdf.py` to generate a styled comparison PDF.
- Report includes, for each manuscript page:
  - small thumbnail image
  - per-approach legibility/confidence table
  - per-approach summary
  - per-approach transcription
- Inputs are loaded from:
  - `chatgpt_ocr_output/page_json`
  - `llm_ocr_full_qwen32b_two_stage_merged/page_json`
- Final output path:
  - `output/pdf/transcription_comparison_report.pdf`

### Layout notes
- Title page with legend and clean visual hierarchy.
- Approach headers color-coded for quick scanning.
- Monospace transcription blocks preserve line breaks for side-by-side interpretation.
