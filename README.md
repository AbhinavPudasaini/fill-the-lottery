# Bill Extraction & IRD Prize Coupon Automation (SQLite + PaddleOCR + Gemini + Playwright DOM Scanner + Stagehand)

This project automates bill extraction and enrollment on the Nepal IRD Taxpayer Incentive Prize Program portal (`https://prize.ird.gov.np/`).

## What It Does

1. **User & Bill Extraction (`database.py`, `ocr.py`, `extractor.py`, `workflow.py`)**:
   - Stores the payer's **name**, **mobile number**, and **address** in SQLite (`lottery.db`).
   - Accepts a bill image from either a local file path or an HTTP(S) image URL.
   - Runs **PaddleOCR (PP-OCRv5)** first and routes high-confidence OCR text to Gemini (structured output), or falls back to Gemini Vision directly when OCR confidence is low.
   - Extracts **Seller PAN number**, **Bill date**, **Bill number**, and **Total amount**.
2. **Fast Playwright DOM Scanner + Stagehand Portal Automation (`ird_dom_scanner.py`, `ird_lottery_agent.py`, `stagehand_config.py`)**:
   - Modeled after a DOM-first architecture (0 LLM calls on the happy path, automatic Stagehand `sh.observe` / `sh.act` fallback if a selector misses).
   - Scans and supports all sections of `https://prize.ird.gov.np/`:
     - **Language Switcher**: Nepali (`नेपाली`) and English (`English`)
     - **Portal Tabs**: `Enroll Bill`, `Enrollment History`, and `Winner List`
     - **Payment Method**: `Cash` (manual form) vs `Electronic (QR/Card)` (auto-enrolled notice)
     - **Bill Details**: `bill_number`, `seller_pan_no`, `bill_date` (handles both AD e.g. `2026-12-15` and BS e.g. `2083-09-01` via IRD's custom calendar dialog), `billed_total_amount`
     - **Payer Details**: `name`, `mobile_number`, `address`
     - **Security Verification (Cloudflare Turnstile)**: Never bypasses or clicks Turnstile; in visible mode (`headless=False`), pauses cleanly so you can complete the Turnstile check manually in the browser before clicking **Generate prize coupon**.
   - Clicks **Generate prize coupon**, waits for the generated coupon result, and saves a screenshot into `screenshots/`.
3. **Crash-Safe Per-Run Logging (`run_logger.py`)**:
   - Every run writes incrementally to `lottery_run_log.txt` (latest run) and archives a timestamped copy under `logs/`.

## Setup

```powershell
python -m pip install -r requirements.txt
playwright install chromium
```

Copy `.env.example` to `.env` and set `GOOGLE_API_KEY` (or `OPENROUTER_KEY` for Stagehand fallback).

## Usage

### 1. Stagehand Observe + DOM Discovery (Fills Form, NEVER Clicks Generate Prize Coupon)

```powershell
python ird_lottery_agent.py --observe-only --bill-number "INV-101" --seller-pan "601234567" --bill-date "2026-12-15" --total-amount "1450.75" --name "Abhinav Sharma" --mobile "9800000000" --address "Kathmandu"
```

This scans every section (Nepali/English, Enroll Bill, Enrollment History, Winner List, Cash vs Electronic), runs `sh.observe(...)` when an LLM API key is configured, fills the form without submitting, and writes:
- `lottery_run_log.txt` + `logs/ird_observe_*.txt`
- `ird_dom_observation.json`
- `screenshots/ird_observed_filled_form_*.png`

### 2. Fill All Details & Save Screenshot (Default Safe Mode — Does NOT Click Generate Prize Coupon)

```powershell
python ird_lottery_agent.py --bill-number "INV-101" --seller-pan "601234567" --bill-date "2083-09-01" --total-amount "1450.75" --name "Abhinav Sharma" --mobile "9800000000" --address "Kathmandu"
```

When ready to actually click **Generate prize coupon** and screenshot the generated coupon (visible browser so you can complete Cloudflare Turnstile manually):

```powershell
python ird_lottery_agent.py --submit --bill-number "INV-101" --seller-pan "601234567" --bill-date "2083-09-01" --total-amount "1450.75" --name "Abhinav Sharma" --mobile "9800000000" --address "Kathmandu"
```

### 3. End-to-End OCR + Gemini Extraction + Portal Enrollment

```powershell
python main.py --name "Abhinav Sharma" --mobile "9800000000" --address "Kathmandu" --image "C:\path\to\bill.jpg" --submit-portal
```

Add `--fill-only` or `--observe-only` instead of `--submit-portal` to test without clicking **Generate prize coupon**.

## Tests

```powershell
pytest
```
