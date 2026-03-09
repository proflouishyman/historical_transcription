# Approach Comparison (2026-03-09)

## Compared outputs
- ChatGPT API run (model `gpt-5`): `chatgpt_ocr_output/`
- Local LLM run (vision `qwen2.5vl:32b` + stage-2 `gpt-oss:20b`): `llm_ocr_full_qwen32b_two_stage_merged/`
- Page-7 reference sample: `reference_page_007.json`

## ChatGPT vs local (all 41 pages)
- Common pages compared: 41
- Average normalized similarity: 0.3364
- Min/Max similarity: 0.0000 / 0.9660
- Lowest-agreement pages: 34, 13, 20, 22, 28
- Highest-agreement pages: 30, 1, 7, 37, 25

## Coverage/cleanliness signals
- Word count total (41 pages):
  - ChatGPT: 4,086
  - Local: 4,192
- `[ILLEGIBLE]` token count:
  - ChatGPT: 125
  - Local: 7
- Average model confidence:
  - ChatGPT: 0.5976
  - Local: 0.2232

## Page-7 reference check (your sample)
Similarity vs reference transcription (`reference_page_007.json`):
- ChatGPT full run: 0.0346
- Local `qwen2.5vl:32b` two-stage: 0.3409
- `qwen2.5vl:7b` single-stage eval: 0.1354
- `qwen2.5vl:7b` two-stage eval: 0.1048
- `gemma3:27b` eval: 0.0066

## Qualitative finding
- Neither approach is universally better across all pages.
- ChatGPT tends to mark uncertainty more often (`[ILLEGIBLE]` much higher).
- Local 32b run produced clear hallucinations on some pages (example page 34 output in Cyrillic), while ChatGPT produced a short but plausible English closing for that page.
- For the specific page-7 gold sample, local 32b was closer than ChatGPT.

## Practical conclusion
- Keep both outputs.
- Use page-level adjudication (or third-pass review) rather than selecting one system globally.
