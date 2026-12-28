from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from playwright.async_api import async_playwright

from database import UserRecord
from extractor import BillDetails
from ird_dom_scanner import (
    capture_portal_screenshot,
    check_submit_readiness_dom,
    click_generate_coupon_dom,
    fill_enroll_bill_inputs_dom,
    normalize_mobile_number,
    normalize_pan_number,
    normalize_total_amount,
    parse_bill_date,
    scan_ird_portal_dom,
    select_bill_date_dom,
    select_payment_method_dom,
    select_portal_tab_dom,
    switch_language_dom,
    wait_for_coupon_result_dom,
)
from ird_lottery_agent import LotterySubmission, submit_ird_lottery_bill
from run_logger import RunLogger
from workflow import BillWorkflow

MOCK_IRD_HTML = """<!doctype html>
<html>
<head><meta charset="utf-8"><title>Taxpayer Incentive Prize Program</title></head>
<body>
<div id="root">
  <header class="portal-header">
    <div class="language-switcher">
      <button type="button" class="language-option" aria-pressed="false" data-lang="ne">नेपाली</button>
      <button type="button" class="language-option-active" aria-pressed="true" data-lang="en">English</button>
    </div>
  </header>
  <div class="portal-workspace">
    <nav class="portal-menu">
      <button type="button" class="portal-tab portal-tab-active" aria-current="page">Enroll Bill</button>
      <button type="button" class="portal-tab">Enrollment History <span class="portal-tab-count">0</span></button>
      <button type="button" class="portal-tab">Winner List</button>
    </nav>
    <div class="payment-method-grid" role="radiogroup">
      <button type="button" role="radio" aria-checked="true" class="payment-method-card payment-method-card-active">Cash Enroll a cash-payment bill</button>
      <button type="button" role="radio" aria-checked="false" class="payment-method-card">Electronic (QR/Card) QR and card payments are enrolled automatically.</button>
    </div>
    <form class="claim-form-card" novalidate>
      <input type="text" name="company_website" class="hidden" style="display:none" value="">
      <label class="field"><span>BILL NO.</span><input type="text" name="bill_number" required value=""></label>
      <label class="field"><span>SELLER PAN NUMBER</span><input type="text" name="seller_pan_no" pattern="[0-9]{9}" maxlength="9" required value=""></label>
      <div class="field">
        <span>BILL DATE</span>
        <div class="nepali-date-picker">
          <button type="button" class="nepali-date-trigger" aria-label="Bill Date" aria-expanded="false">Dec 20, 2026</button>
        </div>
      </div>
      <label class="field"><span>BILLED TOTAL AMOUNT</span><input type="text" name="billed_total_amount" required value=""></label>
      <label class="field"><span>NAME</span><input type="text" name="name" required value=""></label>
      <label class="field"><span>MOBILE NUMBER</span><input type="text" name="mobile_number" pattern="[0-9]{7,15}" required value=""></label>
      <label class="field"><span>ADDRESS</span><input type="text" name="address" required value=""></label>
      <div class="turnstile-verification">
        <input type="hidden" name="cf-turnstile-response" value="">
        <p class="field-hint">Complete the security check before submitting.</p>
      </div>
      <button type="submit" class="primary-button" disabled>Generate prize coupon</button>
    </form>
    <div id="coupon-result" class="coupon-card" style="display:none; padding:16px; border:2px solid green;"></div>
  </div>
</div>
<script>
  const form = document.querySelector('form.claim-form-card');
  const submitBtn = form.querySelector('button[type="submit"]');
  const trigger = form.querySelector('button.nepali-date-trigger');
  const picker = form.querySelector('.nepali-date-picker');
  const months = ['January','February','March','April','May','June','July','August','September','October','November','December'];

  document.querySelectorAll('.language-switcher button').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.language-switcher button').forEach((b) => {
        b.className = 'language-option';
        b.setAttribute('aria-pressed', 'false');
      });
      btn.className = 'language-option-active';
      btn.setAttribute('aria-pressed', 'true');
    });
  });

  document.querySelectorAll('button.portal-tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('button.portal-tab').forEach((b) => {
        b.className = 'portal-tab';
        b.removeAttribute('aria-current');
      });
      btn.className = 'portal-tab portal-tab-active';
      btn.setAttribute('aria-current', 'page');
    });
  });

  document.querySelectorAll('button.payment-method-card').forEach((btn, idx) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('button.payment-method-card').forEach((b) => {
        b.className = 'payment-method-card';
        b.setAttribute('aria-checked', 'false');
      });
      btn.className = 'payment-method-card payment-method-card-active';
      btn.setAttribute('aria-checked', 'true');
      form.style.display = idx === 0 ? '' : 'none';
    });
  });

  trigger.addEventListener('click', () => {
    let pop = picker.querySelector('.nepali-calendar-popover');
    if (pop) { pop.remove(); trigger.setAttribute('aria-expanded', 'false'); return; }
    trigger.setAttribute('aria-expanded', 'true');
    pop = document.createElement('div');
    pop.className = 'nepali-calendar-popover';
    pop.setAttribute('role', 'dialog');
    pop.innerHTML = `
      <div class="nepali-calendar-selects">
        <select aria-label="Month">${months.map((m, i) => `<option value="${i}">${m}</option>`).join('')}</select>
        <select aria-label="Year"><option value="2025">2025</option><option value="2026" selected>2026</option></select>
      </div>
      <div class="nepali-calendar-grid">
        ${Array.from({length: 28}, (_, i) => `<button type="button" class="nepali-calendar-day">${i+1}</button>`).join('')}
      </div>
    `;
    pop.querySelector('select[aria-label="Month"]').value = '11';
    pop.querySelectorAll('button.nepali-calendar-day').forEach((dayBtn) => {
      dayBtn.addEventListener('click', () => {
        const mIdx = parseInt(pop.querySelector('select[aria-label="Month"]').value, 10);
        const yr = pop.querySelector('select[aria-label="Year"]').value;
        trigger.textContent = `${months[mIdx].slice(0, 3)} ${dayBtn.textContent}, ${yr}`;
        pop.remove();
        trigger.setAttribute('aria-expanded', 'false');
      });
    });
    picker.appendChild(pop);
  });

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    const resBox = document.getElementById('coupon-result');
    resBox.style.display = 'block';
    resBox.textContent = 'Prize coupon generated successfully! Coupon Number: IRD-2083-998877';
    document.querySelector('.portal-tab-count').textContent = '1';
  });
</script>
</body>
</html>
"""


class NormalizationAndDateParsingTests(unittest.TestCase):
    def test_parse_ad_and_bs_dates(self) -> None:
        ad_iso = parse_bill_date("2026-12-15")
        self.assertIsNotNone(ad_iso)
        self.assertEqual((ad_iso.calendar, ad_iso.year, ad_iso.month_index, ad_iso.day), ("ad", 2026, 11, 15))

        ad_text = parse_bill_date("Dec 20, 2026")
        self.assertIsNotNone(ad_text)
        self.assertEqual((ad_text.calendar, ad_text.year, ad_text.month_index, ad_text.day), ("ad", 2026, 11, 20))

        ad_dmy = parse_bill_date("25/11/2026")
        self.assertIsNotNone(ad_dmy)
        self.assertEqual((ad_dmy.calendar, ad_dmy.year, ad_dmy.month_index, ad_dmy.day), ("ad", 2026, 10, 25))

        bs_iso = parse_bill_date("2083-09-05")
        self.assertIsNotNone(bs_iso)
        self.assertEqual((bs_iso.calendar, bs_iso.year, bs_iso.month_index, bs_iso.day), ("bs", 2083, 8, 5))

        bs_nep = parse_bill_date("वि.सं. २०८३ पौष ५")
        self.assertIsNotNone(bs_nep)
        self.assertEqual((bs_nep.calendar, bs_nep.year, bs_nep.month_index, bs_nep.day), ("bs", 2083, 8, 5))

        bs_rom = parse_bill_date("2083 Mangsir 16")
        self.assertIsNotNone(bs_rom)
        self.assertEqual((bs_rom.calendar, bs_rom.year, bs_rom.month_index, bs_rom.day), ("bs", 2083, 7, 16))

    def test_field_normalizers(self) -> None:
        self.assertEqual(normalize_pan_number("PAN: ६०१२३४५६७"), "601234567")
        self.assertEqual(normalize_mobile_number("+977 980-123-4567"), "9801234567")
        self.assertEqual(normalize_total_amount("NPR 1,450.75"), "1450.75")
        self.assertEqual(normalize_total_amount(1500.0), "1500")

    def test_run_logger_writes_latest_and_archive_and_redacts_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            latest = Path(directory) / "lottery_run_log.txt"
            archive_dir = Path(directory) / "logs"
            logger = RunLogger(
                latest,
                archive_dir=archive_dir,
                secrets=["TOP_SECRET_KEY"],
                console=False,
            )
            logger.header("TEST RUN", {"Key": "TOP_SECRET_KEY"})
            logger.step("Stage 1", "Filled form")
            logger.section("DOM", '{"ok": true}')
            logger.footer({"Status": "DONE"})

            content = latest.read_text(encoding="utf-8")
            self.assertIn("TEST RUN", content)
            self.assertIn("<REDACTED>", content)
            self.assertNotIn("TOP_SECRET_KEY", content)
            self.assertIsNotNone(logger.archive_path)
            self.assertTrue(logger.archive_path.is_file())

    def test_workflow_build_submission_maps_user_and_bill_details(self) -> None:
        user = UserRecord(id=1, name="Sita Rai", mobile_number="9841000000", address="Pokhara")
        bill = BillDetails(
            pan_number="601234567",
            bill_date="2026-12-15",
            bill_number="INV-42",
            total_amount=990.5,
        )
        sub = BillWorkflow.build_submission(user, bill)
        self.assertEqual(sub.bill_number, "INV-42")
        self.assertEqual(sub.seller_pan_no, "601234567")
        self.assertEqual(sub.bill_date, "2026-12-15")
        self.assertEqual(sub.billed_total_amount, 990.5)
        self.assertEqual(sub.payer_name, "Sita Rai")
        self.assertEqual(sub.mobile_number, "9841000000")
        self.assertEqual(sub.address, "Pokhara")


class MockPortalPlaywrightDOMTests(unittest.TestCase):
    def test_dom_scanner_fills_form_clicks_coupon_and_saves_screenshot(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as directory:
                html_file = Path(directory) / "mock_ird.html"
                html_file.write_text(MOCK_IRD_HTML, encoding="utf-8")
                shot_dir = Path(directory) / "screenshots"

                async with async_playwright() as p:
                    browser = await p.chromium.launch(
                        headless=True,
                        args=["--no-sandbox", "--disable-dev-shm-usage"],
                    )
                    page = await browser.new_page(viewport={"width": 1280, "height": 900})
                    await page.goto(html_file.as_uri(), wait_until="domcontentloaded")

                    # 1. Scan initial DOM
                    scan = await scan_ird_portal_dom(page)
                    self.assertEqual(scan["activeLanguage"], "en")
                    self.assertEqual(len(scan["portalTabs"]), 3)
                    self.assertEqual(len(scan["paymentMethods"]), 2)
                    self.assertTrue(scan["hasForm"])
                    self.assertNotIn("company_website", scan["fields"])

                    # 2. Test tab, language, and payment switches
                    await switch_language_dom(page, "ne")
                    self.assertEqual((await scan_ird_portal_dom(page))["activeLanguage"], "ne")
                    await switch_language_dom(page, "en")

                    await select_payment_method_dom(page, "electronic")
                    self.assertFalse((await scan_ird_portal_dom(page))["hasForm"])
                    await select_payment_method_dom(page, "cash")
                    self.assertTrue((await scan_ird_portal_dom(page))["hasForm"])

                    await select_portal_tab_dom(page, "winners")
                    await select_portal_tab_dom(page, "enroll")

                    # 3. Fill all Bill Details & Payer Details
                    fill_res = await fill_enroll_bill_inputs_dom(
                        page,
                        bill_number="INV-999",
                        seller_pan_no="601234567",
                        billed_total_amount="1234.50",
                        payer_name="Abhinav Sharma",
                        mobile_number="9800000000",
                        address="Kathmandu",
                    )
                    self.assertTrue(fill_res["ok"])
                    # Ensure honeypot was NEVER touched
                    honeypot_val = await page.evaluate(
                        "document.querySelector('input[name=\"company_website\"]').value"
                    )
                    self.assertEqual(honeypot_val, "")

                    # 4. Select Bill Date via calendar dialog
                    date_res = await select_bill_date_dom(page, "2026-11-12", restore_language="en")
                    self.assertTrue(date_res["selected"])
                    self.assertEqual(date_res["display_text"], "Nov 12, 2026")

                    # 5. Turnstile pending -> submit button disabled -> readyToSubmit False
                    readiness = await check_submit_readiness_dom(page)
                    self.assertTrue(readiness["turnstilePresent"])
                    self.assertFalse(readiness["turnstileVerified"])
                    self.assertFalse(readiness["readyToSubmit"])

                    # 6. Simulate human completing Turnstile & enabling submit button
                    await page.evaluate(
                        """(() => {
                            document.querySelector('input[name="cf-turnstile-response"]').value = 'verified-token';
                            document.querySelector('button[type="submit"]').disabled = false;
                        })()"""
                    )
                    readiness_ok = await check_submit_readiness_dom(page)
                    self.assertTrue(readiness_ok["readyToSubmit"])

                    # 7. Click Generate Prize Coupon, detect coupon, and save screenshot!
                    click_res = await click_generate_coupon_dom(page)
                    self.assertTrue(click_res["clicked"])

                    outcome = await wait_for_coupon_result_dom(page, previous_history_count="0", timeout_s=5.0)
                    self.assertEqual(outcome["status"], "coupon_generated")
                    self.assertEqual(outcome["couponCode"], "IRD-2083-998877")
                    self.assertTrue(outcome["historyIncremented"])

                    shot_path = await capture_portal_screenshot(page, shot_dir, prefix="prize_coupon_test")
                    self.assertTrue(shot_path.is_file())
                    self.assertGreater(shot_path.stat().st_size, 1000)

                    await browser.close()

        asyncio.run(_run())

    def test_end_to_end_submit_reports_user_action_when_turnstile_blocks_headless(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as directory:
                html_file = Path(directory) / "mock_ird.html"
                html_file.write_text(MOCK_IRD_HTML, encoding="utf-8")
                log_file = Path(directory) / "run.log"
                shot_dir = Path(directory) / "shots"

                submission = LotterySubmission(
                    bill_number="INV-101",
                    seller_pan_no="601234567",
                    bill_date="2026-12-15",
                    billed_total_amount="500",
                    payer_name="Abhinav Sharma",
                    mobile_number="9800000000",
                    address="Kathmandu",
                )
                result = await submit_ird_lottery_bill(
                    submission,
                    url=html_file.as_uri(),
                    submit=True,
                    headless=True,
                    enable_stagehand_fallback=False,
                    wait_for_human_captcha_seconds=0,
                    screenshot_dir=shot_dir,
                    log_file=log_file,
                    archive_dir=Path(directory) / "logs",
                )
                self.assertTrue(result.needs_user_action)
                self.assertIn("Turnstile", result.user_action_message)
                self.assertFalse(result.submitted)
                self.assertTrue(Path(result.log_file).is_file())
                self.assertGreaterEqual(len(result.screenshots_taken), 2)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
