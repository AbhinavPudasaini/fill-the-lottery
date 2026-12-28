from __future__ import annotations

import argparse
import asyncio
import inspect
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, Union

from playwright.async_api import async_playwright
from stagehand import Stagehand, local_browser

from ird_dom_scanner import (
    IRD_PRIZE_URL,
    LanguageCode,
    PaymentMethod,
    capture_portal_screenshot,
    check_submit_readiness_dom,
    click_generate_coupon_dom,
    fill_enroll_bill_inputs_dom,
    normalize_mobile_number,
    normalize_pan_number,
    normalize_total_amount,
    scan_ird_portal_dom,
    select_bill_date_dom,
    select_payment_method_dom,
    select_portal_tab_dom,
    switch_language_dom,
    wait_for_coupon_result_dom,
    wait_for_ird_portal_ready,
)
from run_logger import DEFAULT_LOG_DIR, DEFAULT_RUN_LOG_PATH, RunLogger
from stagehand_config import (
    LLMProvider,
    format_act_result,
    format_observed_items,
    resolve_stagehand_model_config,
)

DEFAULT_SCREENSHOT_DIR = Path(__file__).with_name("screenshots")
DEFAULT_DOM_REPORT_PATH = Path(__file__).with_name("ird_dom_observation.json")

RunMode = Literal["observe_only", "fill_only", "submit"]


@dataclass
class LotterySubmission:
    """All fields required to fill the IRD Taxpayer Incentive Prize Program form."""

    bill_number: str
    seller_pan_no: str
    bill_date: str
    billed_total_amount: Union[str, int, float]
    payer_name: str
    mobile_number: str
    address: str
    payment_method: PaymentMethod = "cash"
    language: LanguageCode = "en"

    def normalized_summary(self) -> dict[str, str]:
        return {
            "Bill Number": (self.bill_number or "").strip(),
            "Seller PAN No.": normalize_pan_number(self.seller_pan_no),
            "Bill Date": (self.bill_date or "").strip(),
            "Bill Total Amount": normalize_total_amount(self.billed_total_amount),
            "Payer Name": (self.payer_name or "").strip(),
            "Mobile Number": normalize_mobile_number(self.mobile_number),
            "Address": (self.address or "").strip(),
            "Payment Method": self.payment_method,
            "UI Language": self.language,
        }


@dataclass
class LotteryRunResult:
    """Structured outcome of an IRD prize portal run (observe, fill-only, or full submit)."""

    url: str
    final_url: str
    mode: RunMode
    stage_reached: str
    log_file: str
    archive_log_file: Optional[str] = None
    dom_report_file: Optional[str] = None
    screenshots_taken: list[str] = field(default_factory=list)
    coupon_screenshot_path: Optional[str] = None
    filled_fields: dict[str, Any] = field(default_factory=dict)
    bill_date_result: dict[str, Any] = field(default_factory=dict)
    dom_scan: dict[str, Any] = field(default_factory=dict)
    stagehand_observations: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    used_stagehand_fallback: bool = False
    submitted: bool = False
    coupon_generated: bool = False
    coupon_code: str = ""
    result_text: str = ""
    needs_user_action: bool = False
    user_action_message: str = ""


async def _get_page_url(page: Any) -> str:
    url_attr = getattr(page, "url", "")
    if callable(url_attr):
        val = url_attr()
        if inspect.isawaitable(val):
            val = await val
        return str(val or "")
    return str(url_attr or "")


def _serialize_observed_items(items: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in items:
        out.append(
            {
                "description": str(getattr(item, "description", "") or ""),
                "method": str(getattr(item, "method", "") or ""),
                "selector": str(getattr(item, "selector", "") or ""),
                "arguments": list(getattr(item, "arguments", None) or []),
            }
        )
    return out


async def _stagehand_observe_section(
    sh: Optional[Stagehand],
    page: Any,
    *,
    section_key: str,
    instruction: str,
    logger: RunLogger,
) -> list[dict[str, Any]]:
    """Run `sh.observe(...)` for a portal section and record the result in the run log."""
    if sh is None:
        logger.step(f"Observe [{section_key}]", "Stagehand not configured (no LLM API key); skipping sh.observe.")
        return []
    try:
        obs_res = await sh.observe(instruction, page=page)
        items = list(getattr(obs_res, "data", None) or [])
        logger.section(f"Stagehand sh.observe: {section_key}", format_observed_items(items))
        return _serialize_observed_items(items)
    except Exception as exc:
        logger.error(f"Stagehand sh.observe ({section_key})", exc)
        return []


async def _fill_missing_fields_with_stagehand(
    *,
    sh: Optional[Stagehand],
    page: Any,
    missing_fields: dict[str, str],
    logger: RunLogger,
) -> dict[str, bool]:
    """Fallback filler using Stagehand `sh.act` ONLY for inputs that the DOM scanner could not fill."""
    results: dict[str, bool] = {}
    if not missing_fields:
        return results
    if sh is None:
        logger.step("Stagehand Fallback", "Cannot run Stagehand fallback because no LLM API key is configured.")
        return {k: False for k in missing_fields}

    field_labels = {
        "bill_number": "Bill No. / Bill Number input field",
        "seller_pan_no": "Seller PAN Number input field",
        "billed_total_amount": "Billed Total Amount input field",
        "name": "Payer Name input field",
        "mobile_number": "Mobile Number input field",
        "address": "Address input field",
    }

    for field_name, field_value in missing_fields.items():
        if not field_value:
            results[field_name] = False
            continue
        desc = field_labels.get(field_name, field_name)
        try:
            act_res = await sh.act(
                f"Type %value% into the {desc}.",
                page=page,
                variables={"value": field_value},
            )
            ok = bool(getattr(getattr(act_res, "data", act_res), "success", False))
            logger.step("Stagehand Fallback Fill", f"{field_name} -> {format_act_result(act_res)}")
            results[field_name] = ok
        except Exception as exc:
            logger.error(f"Stagehand Fallback Fill ({field_name})", exc)
            results[field_name] = False
    return results


class _BrowserSession:
    """Manages either a Stagehand (`local_browser` + `Stagehand.create`) session or a pure Playwright session."""

    def __init__(
        self,
        *,
        headless: bool,
        enable_stagehand: bool,
        primary_llm_provider: LLMProvider,
        logger: RunLogger,
        stagehand_required: bool = False,
    ) -> None:
        self.headless = headless
        self.enable_stagehand = enable_stagehand
        self.primary_llm_provider = primary_llm_provider
        self.logger = logger
        self.stagehand_required = stagehand_required

        self.stagehand: Optional[Stagehand] = None
        self.browser: Any = None
        self.context: Any = None
        self.page: Any = None
        self._playwright: Any = None
        self.engine_label: str = "Playwright DOM Scanner (0 LLM calls)"

    async def __aenter__(self) -> "_BrowserSession":
        model: Any = None
        api_key: Optional[str] = None
        if self.enable_stagehand:
            model, api_key, resolved_label = resolve_stagehand_model_config(
                primary_provider=self.primary_llm_provider,
                required=self.stagehand_required,
            )
            if model is not None:
                self.engine_label = f"Stagehand + Playwright DOM Scanner ({resolved_label})"

        if model is not None:
            launch_kwargs: dict[str, Any] = {
                "headless": self.headless,
                "viewport_width": 1440,
                "viewport_height": 1000,
                "device_scale_factor": 1.0,
                "has_touch": False,
                "ignore_https_errors": True,
            }
            if self.headless:
                launch_kwargs["chromium_sandbox"] = False
                launch_kwargs["args"] = ["--no-sandbox", "--disable-dev-shm-usage"]

            self.logger.step(
                "Browser Launch",
                f"Launching Stagehand local Chromium (headless={self.headless})...",
            )
            self.browser = await local_browser.launch(**launch_kwargs)
            self.stagehand = await Stagehand.create(
                browser=self.browser,
                model=model,
                model_api_key=api_key,
                dom_settle_timeout_ms=3_000,
            )
            self.page = (
                await self.browser.context.active_page()
                or await self.browser.context.new_page()
            )
            self.logger.step("Stagehand Init", f"Stagehand attached -> {self.engine_label}")
            return self

        # Pure Playwright fallback when Stagehand is disabled or no LLM API key is set
        self.logger.step(
            "Browser Launch",
            f"Launching Playwright Chromium in fast DOM-scanner mode (headless={self.headless}; no LLM API key needed)...",
        )
        self._playwright = await async_playwright().start()
        pw_kwargs: dict[str, Any] = {"headless": self.headless}
        if self.headless:
            pw_kwargs["args"] = ["--no-sandbox", "--disable-dev-shm-usage"]
        self.browser = await self._playwright.chromium.launch(**pw_kwargs)
        self.context = await self.browser.new_context(
            viewport={"width": 1440, "height": 1000},
            ignore_https_errors=True,
        )
        self.page = await self.context.new_page()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.stagehand is not None:
            try:
                await self.stagehand.close()
            except Exception:
                pass
        if self.context is not None:
            try:
                await self.context.close()
            except Exception:
                pass
        if self.browser is not None:
            try:
                await self.browser.close()
            except Exception:
                pass
        if self._playwright is not None:
            try:
                await self._playwright.stop()
            except Exception:
                pass


async def observe_ird_portal_with_stagehand(
    submission: Optional[LotterySubmission] = None,
    *,
    url: str = IRD_PRIZE_URL,
    headless: bool = False,
    primary_llm_provider: LLMProvider = "google",
    screenshot_dir: Union[str, Path] = DEFAULT_SCREENSHOT_DIR,
    log_file: Union[str, Path] = DEFAULT_RUN_LOG_PATH,
    archive_dir: Optional[Union[str, Path]] = DEFAULT_LOG_DIR,
    dom_report_file: Union[str, Path] = DEFAULT_DOM_REPORT_PATH,
    require_stagehand_llm: bool = False,
) -> LotteryRunResult:
    """Observe ALL sections of `https://prize.ird.gov.np/` using Stagehand `.observe()` + DOM scanner,
    fill the Enroll Bill form (optional/sample data), and NEVER click 'Generate prize coupon'.

    Sections inspected and logged:
      - Language Switcher (Nepali / English)
      - Portal Tabs (Enroll Bill, Enrollment History, Winner List)
      - Payment Method (Cash vs Electronic QR/Card)
      - Bill Details & Bill Date Picker & Payer Details & Generate Prize Coupon (observed only!)
    """
    sample = submission or LotterySubmission(
        bill_number="TEST-001",
        seller_pan_no="601234567",
        bill_date="2026-12-15",
        billed_total_amount="1500",
        payer_name="Test Payer",
        mobile_number="9800000000",
        address="Kathmandu",
        payment_method="cash",
        language="en",
    )

    logger = RunLogger(
        log_path=log_file,
        archive_dir=archive_dir,
        run_prefix="ird_observe",
    )
    logger.header(
        "IRD PRIZE PORTAL — STAGEHAND OBSERVE & DOM DISCOVERY (NO SUBMIT)",
        {
            "Target URL": url,
            "Mode": "observe_only (NEVER clicks Generate Prize Coupon)",
            "Headless": str(headless),
            "Log File": str(logger.log_path.resolve()),
            "Archive Log": str(logger.archive_path.resolve()) if logger.archive_path else "Disabled",
            "DOM Report": str(Path(dom_report_file).resolve()),
            **sample.normalized_summary(),
        },
    )

    screenshots_taken: list[str] = []
    observations: dict[str, list[dict[str, Any]]] = {}
    dom_sections: dict[str, Any] = {}
    filled_fields: dict[str, Any] = {}
    bill_date_result: dict[str, Any] = {}
    stage_reached = "Stage 0 (Init)"
    final_url = url

    try:
        async with _BrowserSession(
            headless=headless,
            enable_stagehand=True,
            primary_llm_provider=primary_llm_provider,
            logger=logger,
            stagehand_required=require_stagehand_llm,
        ) as session:
            page = session.page
            sh = session.stagehand
            engine_label = session.engine_label

            logger.step("Stage 0", f"Navigating to {url}...")
            await page.goto(url, wait_until="domcontentloaded", timeout=30_000)
            ready = await wait_for_ird_portal_ready(page, timeout_s=15.0)
            logger.step("Stage 0 Ready", str(ready))
            final_url = await _get_page_url(page)

            # 1. Observe default Nepali view
            stage_reached = "Stage 1 (Observe Nepali & Language Switcher)"
            dom_sections["nepali_default"] = await scan_ird_portal_dom(page)
            logger.section("DOM Scan: Nepali Default", json.dumps(dom_sections["nepali_default"], indent=2, ensure_ascii=False))
            observations["language_switcher_and_tabs_nepali"] = await _stagehand_observe_section(
                sh,
                page,
                section_key="language_switcher_and_tabs_nepali",
                instruction=(
                    "Find the Nepali/English language switcher buttons and the main portal navigation tabs "
                    "(Enroll Bill, Enrollment History, Winner List)."
                ),
                logger=logger,
            )

            # 2. Switch to English & observe Enroll Bill + Payment Method
            stage_reached = "Stage 2 (Observe English Enroll Bill & Payment Methods)"
            lang_res = await switch_language_dom(page, "en")
            logger.step("Stage 2 Language", f"Switched to English: {lang_res}")
            dom_sections["english_enroll_cash"] = await scan_ird_portal_dom(page)
            logger.section("DOM Scan: English Enroll Bill (Cash)", json.dumps(dom_sections["english_enroll_cash"], indent=2, ensure_ascii=False))
            observations["enroll_bill_payment_and_form"] = await _stagehand_observe_section(
                sh,
                page,
                section_key="enroll_bill_payment_and_form",
                instruction=(
                    "Find the payment method options (Cash and Electronic QR/Card), all Bill Details inputs "
                    "(Bill No., Seller PAN Number, Bill Date, Billed Total Amount), all Payer Details inputs "
                    "(Name, Mobile Number, Address), and the Generate prize coupon button."
                ),
                logger=logger,
            )

            # 3. Inspect Electronic (QR/Card) payment method DOM
            stage_reached = "Stage 3 (Observe Electronic Payment Method)"
            elec_click = await select_payment_method_dom(page, "electronic")
            logger.step("Stage 3 Electronic", f"Selected Electronic card: {elec_click}")
            dom_sections["english_enroll_electronic"] = await scan_ird_portal_dom(page)
            logger.section("DOM Scan: Electronic (QR/Card)", json.dumps(dom_sections["english_enroll_electronic"], indent=2, ensure_ascii=False))
            observations["electronic_payment_view"] = await _stagehand_observe_section(
                sh,
                page,
                section_key="electronic_payment_view",
                instruction="Find the payment method buttons and any messages or buttons shown for Electronic (QR/Card) payments.",
                logger=logger,
            )
            await select_payment_method_dom(page, "cash")

            # 4. Inspect Enrollment History tab
            stage_reached = "Stage 4 (Observe Enrollment History Tab)"
            hist_click = await select_portal_tab_dom(page, "history")
            logger.step("Stage 4 History Tab", f"Opened Enrollment History: {hist_click}")
            dom_sections["english_enrollment_history"] = await scan_ird_portal_dom(page)
            logger.section("DOM Scan: Enrollment History", json.dumps(dom_sections["english_enrollment_history"], indent=2, ensure_ascii=False))
            observations["enrollment_history"] = await _stagehand_observe_section(
                sh,
                page,
                section_key="enrollment_history",
                instruction="Find all controls and buttons in the Enrollment History section.",
                logger=logger,
            )

            # 5. Inspect Winner List tab
            stage_reached = "Stage 5 (Observe Winner List Tab)"
            win_click = await select_portal_tab_dom(page, "winners")
            logger.step("Stage 5 Winner List Tab", f"Opened Winner List: {win_click}")
            dom_sections["english_winner_list"] = await scan_ird_portal_dom(page)
            logger.section("DOM Scan: Winner List", json.dumps(dom_sections["english_winner_list"], indent=2, ensure_ascii=False))
            observations["winner_list"] = await _stagehand_observe_section(
                sh,
                page,
                section_key="winner_list",
                instruction="Find the filters, date pickers, and winner list items in the Winner List section.",
                logger=logger,
            )

            # 6. Return to Enroll Bill (Cash) & fill form WITHOUT clicking Generate prize coupon
            stage_reached = "Stage 6 (Fill Form Without Submitting)"
            await select_portal_tab_dom(page, "enroll")
            await select_payment_method_dom(page, "cash")

            fill_res = await fill_enroll_bill_inputs_dom(
                page,
                bill_number=sample.bill_number,
                seller_pan_no=sample.seller_pan_no,
                billed_total_amount=normalize_total_amount(sample.billed_total_amount),
                payer_name=sample.payer_name,
                mobile_number=sample.mobile_number,
                address=sample.address,
            )
            filled_fields = fill_res.get("fields", {})
            logger.section("Stage 6 DOM Fill Result", json.dumps(fill_res, indent=2, ensure_ascii=False))

            if sample.bill_date:
                bill_date_result = await select_bill_date_dom(
                    page,
                    sample.bill_date,
                    restore_language=sample.language,
                )
                logger.section("Stage 6 Bill Date Result", json.dumps(bill_date_result, indent=2, ensure_ascii=False))

            dom_sections["after_fill_no_submit"] = await scan_ird_portal_dom(page)
            shot_path = await capture_portal_screenshot(
                page,
                screenshot_dir,
                prefix="ird_observed_filled_form",
                full_page=True,
            )
            screenshots_taken.append(str(shot_path.resolve()))
            logger.step("Stage 6 Screenshot", f"Saved filled-form observation screenshot (NOT submitted): {shot_path}")

            report_path = Path(dom_report_file)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_payload = {
                "url": final_url,
                "stagehand_engine": engine_label,
                "dom_sections": dom_sections,
                "stagehand_observations": observations,
                "filled_fields": filled_fields,
                "bill_date_result": bill_date_result,
            }
            report_path.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")
            logger.step("DOM Report Saved", str(report_path.resolve()))

            stage_reached = "Observe Complete (Form Filled, Generate Prize Coupon NOT Clicked)"
            logger.footer(
                {
                    "Status": "SUCCESS (Observe Only - Not Submitted)",
                    "Stagehand Engine": engine_label,
                    "DOM Report": str(report_path.resolve()),
                    "Screenshots": ", ".join(screenshots_taken),
                    "Log File": str(logger.log_path.resolve()),
                }
            )
            return LotteryRunResult(
                url=url,
                final_url=final_url,
                mode="observe_only",
                stage_reached=stage_reached,
                log_file=str(logger.log_path.resolve()),
                archive_log_file=str(logger.archive_path.resolve()) if logger.archive_path else None,
                dom_report_file=str(report_path.resolve()),
                screenshots_taken=screenshots_taken,
                filled_fields=filled_fields,
                bill_date_result=bill_date_result,
                dom_scan=dom_sections,
                stagehand_observations=observations,
                submitted=False,
                coupon_generated=False,
            )
    except Exception as exc:
        logger.error(stage_reached, exc)
        raise


async def submit_ird_lottery_bill(
    submission: LotterySubmission,
    *,
    url: str = IRD_PRIZE_URL,
    submit: bool = True,
    headless: bool = False,
    enable_stagehand_fallback: bool = True,
    primary_llm_provider: LLMProvider = "google",
    wait_for_human_captcha_seconds: float = 120.0,
    screenshot_dir: Union[str, Path] = DEFAULT_SCREENSHOT_DIR,
    log_file: Union[str, Path] = DEFAULT_RUN_LOG_PATH,
    archive_dir: Optional[Union[str, Path]] = DEFAULT_LOG_DIR,
) -> LotteryRunResult:
    """Fast Playwright DOM-scanner-first bill enrollment on `https://prize.ird.gov.np/`,
    with automatic Stagehand fallback, crash-safe run logging, and generated prize coupon screenshot capture.

    Cloudflare Turnstile policy:
      - NEVER clicks, solves, or bypasses Cloudflare Turnstile.
      - If Turnstile verification is required before 'Generate prize coupon' enables:
        - In visible browser mode (`headless=False`), pauses cleanly so the user can complete
          the verification directly in the browser, then clicks 'Generate prize coupon' and
          captures the screenshot of the generated coupon.
        - In headless mode (or on timeout), stops cleanly with `needs_user_action=True`.
    """
    mode: RunMode = "submit" if submit else "fill_only"
    logger = RunLogger(
        log_path=log_file,
        archive_dir=archive_dir,
        run_prefix="lottery_run",
    )
    logger.header(
        "IRD PRIZE COUPON ENROLLMENT RUN (DOM SCANNER + STAGEHAND FALLBACK)",
        {
            "Target URL": url,
            "Mode": mode,
            "Headless": str(headless),
            "Stagehand Fallback": "ENABLED" if enable_stagehand_fallback else "DISABLED",
            "Log File": str(logger.log_path.resolve()),
            "Archive Log": str(logger.archive_path.resolve()) if logger.archive_path else "Disabled",
            **submission.normalized_summary(),
        },
    )

    screenshots_taken: list[str] = []
    coupon_screenshot_path: Optional[str] = None
    filled_fields: dict[str, Any] = {}
    bill_date_result: dict[str, Any] = {}
    dom_scan: dict[str, Any] = {}
    used_stagehand_fallback = False
    submitted = False
    coupon_generated = False
    coupon_code = ""
    result_text = ""
    needs_user_action = False
    user_action_message = ""
    stage_reached = "Stage 0 (Init)"
    final_url = url

    try:
        async with _BrowserSession(
            headless=headless,
            enable_stagehand=enable_stagehand_fallback,
            primary_llm_provider=primary_llm_provider,
            logger=logger,
            stagehand_required=False,
        ) as session:
            page = session.page
            sh = session.stagehand
            engine_label = session.engine_label

            # Stage 0: Open portal & wait for SPA readiness
            logger.step("Stage 0", f"Opening {url}...")
            await page.goto(url, wait_until="domcontentloaded", timeout=30_000)
            ready = await wait_for_ird_portal_ready(page, timeout_s=15.0)
            logger.step("Stage 0 Ready", str(ready))
            final_url = await _get_page_url(page)

            # Stage 1: Fast DOM scan & select language / tab / payment method
            stage_reached = "Stage 1 (DOM Scan & Navigation)"
            await switch_language_dom(page, submission.language)
            await select_portal_tab_dom(page, "enroll")
            pay_res = await select_payment_method_dom(page, submission.payment_method)
            logger.step("Stage 1 Payment Method", str(pay_res))

            dom_scan = await scan_ird_portal_dom(page)
            logger.section("Stage 1 Initial DOM Scan (0 LLM calls)", json.dumps(dom_scan, indent=2, ensure_ascii=False))

            # Electronic (QR/Card) payments are auto-enrolled by IRD — no manual form exists
            if submission.payment_method == "electronic":
                stage_reached = "Stage 1 (Electronic Payment Auto-Enrolled)"
                elec_shot = await capture_portal_screenshot(
                    page,
                    screenshot_dir,
                    prefix="ird_electronic_auto_enrolled",
                    full_page=True,
                )
                screenshots_taken.append(str(elec_shot.resolve()))
                msg = (
                    "Electronic (QR/Card) payments are enrolled automatically on the IRD Prize Portal; "
                    "manual form submission is only available for Cash payments."
                )
                logger.step("Stage 1 Complete", msg)
                logger.footer(
                    {
                        "Status": "INFO (Electronic Auto-Enrolled)",
                        "Screenshots": ", ".join(screenshots_taken),
                        "Log File": str(logger.log_path.resolve()),
                    }
                )
                return LotteryRunResult(
                    url=url,
                    final_url=final_url,
                    mode=mode,
                    stage_reached=stage_reached,
                    log_file=str(logger.log_path.resolve()),
                    archive_log_file=str(logger.archive_path.resolve()) if logger.archive_path else None,
                    screenshots_taken=screenshots_taken,
                    dom_scan=dom_scan,
                    result_text=msg,
                )

            # Record pre-submit Enrollment History count to detect post-submit increment
            prev_history_count = "0"
            for tab in dom_scan.get("portalTabs", []):
                if tab.get("key") == "history" and tab.get("countText"):
                    prev_history_count = str(tab["countText"])

            # Stage 2: Fast DOM Fill for Bill Details + Payer Details (0 LLM calls)
            stage_reached = "Stage 2 (Fill Bill & Payer Details)"
            normalized_values = {
                "bill_number": (submission.bill_number or "").strip(),
                "seller_pan_no": normalize_pan_number(submission.seller_pan_no),
                "billed_total_amount": normalize_total_amount(submission.billed_total_amount),
                "name": (submission.payer_name or "").strip(),
                "mobile_number": normalize_mobile_number(submission.mobile_number),
                "address": (submission.address or "").strip(),
            }
            fill_res = await fill_enroll_bill_inputs_dom(
                page,
                bill_number=normalized_values["bill_number"],
                seller_pan_no=normalized_values["seller_pan_no"],
                billed_total_amount=normalized_values["billed_total_amount"],
                payer_name=normalized_values["name"],
                mobile_number=normalized_values["mobile_number"],
                address=normalized_values["address"],
            )
            filled_fields = fill_res.get("fields", {})
            logger.section("Stage 2 DOM Input Fill (0 LLM calls)", json.dumps(fill_res, indent=2, ensure_ascii=False))

            # Stagehand fallback ONLY for inputs that failed DOM fill
            missing_inputs = {
                name: normalized_values[name]
                for name, info in filled_fields.items()
                if not info.get("filled") and normalized_values.get(name)
            }
            if missing_inputs and sh is not None:
                used_stagehand_fallback = True
                logger.step("Stage 2 Fallback", f"Falling back to Stagehand for fields: {list(missing_inputs.keys())}")
                fb_res = await _fill_missing_fields_with_stagehand(
                    sh=sh,
                    page=page,
                    missing_fields=missing_inputs,
                    logger=logger,
                )
                logger.step("Stage 2 Fallback Result", str(fb_res))

            # Select Bill Date via fast DOM date picker (supports both AD and BS dates)
            if submission.bill_date:
                bill_date_result = await select_bill_date_dom(
                    page,
                    submission.bill_date,
                    restore_language=submission.language,
                )
                logger.step("Stage 2 Bill Date (DOM)", str(bill_date_result))
                if not bill_date_result.get("selected") and sh is not None:
                    used_stagehand_fallback = True
                    try:
                        act_date = await sh.act(
                            f"Open the Bill Date calendar and select the date {submission.bill_date}.",
                            page=page,
                        )
                        logger.step("Stage 2 Bill Date (Stagehand Fallback)", format_act_result(act_date))
                    except Exception as exc:
                        logger.error("Stage 2 Bill Date Stagehand Fallback", exc)

            # Save filled-form screenshot
            filled_shot = await capture_portal_screenshot(
                page,
                screenshot_dir,
                prefix="ird_filled_form",
                full_page=True,
            )
            screenshots_taken.append(str(filled_shot.resolve()))
            logger.step("Stage 2 Screenshot", f"Saved filled form screenshot: {filled_shot}")

            # If fill-only mode, stop safely before clicking Generate prize coupon
            if not submit:
                stage_reached = "Stage 2 Complete (Fill Only - Generate Prize Coupon NOT Clicked)"
                dom_scan = await scan_ird_portal_dom(page)
                logger.footer(
                    {
                        "Status": "SUCCESS (Fill Only - Not Submitted)",
                        "Stagehand Fallback Used": str(used_stagehand_fallback),
                        "Screenshots": ", ".join(screenshots_taken),
                        "Log File": str(logger.log_path.resolve()),
                    }
                )
                return LotteryRunResult(
                    url=url,
                    final_url=await _get_page_url(page),
                    mode=mode,
                    stage_reached=stage_reached,
                    log_file=str(logger.log_path.resolve()),
                    archive_log_file=str(logger.archive_path.resolve()) if logger.archive_path else None,
                    screenshots_taken=screenshots_taken,
                    filled_fields=filled_fields,
                    bill_date_result=bill_date_result,
                    dom_scan=dom_scan,
                    used_stagehand_fallback=used_stagehand_fallback,
                    submitted=False,
                    coupon_generated=False,
                )

            # Stage 3: Check Turnstile & Submit Readiness (NEVER bypass or click Turnstile!)
            stage_reached = "Stage 3 (Security Verification Check)"
            readiness = await check_submit_readiness_dom(page)
            logger.step("Stage 3 Readiness", str(readiness))

            if not readiness.get("readyToSubmit"):
                turnstile_blocking = bool(
                    readiness.get("turnstilePresent") and not readiness.get("turnstileVerified")
                )
                if turnstile_blocking and not headless and wait_for_human_captcha_seconds > 0:
                    await page.evaluate(
                        """(() => {
                            const el = document.querySelector('.turnstile-verification') || document.querySelector('button[type="submit"]');
                            if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
                        })()"""
                    )
                    logger.step(
                        "Stage 3 Human Action",
                        f"Cloudflare Turnstile security verification is required. Please complete it in the visible "
                        f"browser window within {int(wait_for_human_captcha_seconds)}s...",
                    )
                    deadline = asyncio.get_event_loop().time() + wait_for_human_captcha_seconds
                    while asyncio.get_event_loop().time() < deadline:
                        await asyncio.sleep(1.0)
                        readiness = await check_submit_readiness_dom(page)
                        if readiness.get("readyToSubmit"):
                            logger.step("Stage 3 Human Action", "Security verification completed! Submit button is now enabled.")
                            break

            if not readiness.get("readyToSubmit"):
                needs_user_action = True
                if readiness.get("turnstilePresent") and not readiness.get("turnstileVerified"):
                    user_action_message = (
                        "Cloudflare Turnstile security verification must be completed manually by a human "
                        "before clicking 'Generate prize coupon'. Re-run with headless=False to complete it in the browser."
                    )
                elif readiness.get("invalidFields") or readiness.get("emptyRequired"):
                    user_action_message = (
                        f"Form validation prevented submission. invalidFields={readiness.get('invalidFields')}, "
                        f"emptyRequired={readiness.get('emptyRequired')}"
                    )
                else:
                    user_action_message = (
                        "The 'Generate prize coupon' button is currently disabled and requires user review."
                    )

                stage_reached = "Stage 3 (User Action Required)"
                logger.step("Stage 3 Blocked", user_action_message)
                blocked_shot = await capture_portal_screenshot(
                    page,
                    screenshot_dir,
                    prefix="ird_user_action_required",
                    full_page=True,
                )
                screenshots_taken.append(str(blocked_shot.resolve()))
                logger.footer(
                    {
                        "Status": "USER ACTION REQUIRED",
                        "Reason": user_action_message,
                        "Screenshots": ", ".join(screenshots_taken),
                        "Log File": str(logger.log_path.resolve()),
                    }
                )
                return LotteryRunResult(
                    url=url,
                    final_url=await _get_page_url(page),
                    mode=mode,
                    stage_reached=stage_reached,
                    log_file=str(logger.log_path.resolve()),
                    archive_log_file=str(logger.archive_path.resolve()) if logger.archive_path else None,
                    screenshots_taken=screenshots_taken,
                    filled_fields=filled_fields,
                    bill_date_result=bill_date_result,
                    dom_scan=await scan_ird_portal_dom(page),
                    used_stagehand_fallback=used_stagehand_fallback,
                    submitted=False,
                    coupon_generated=False,
                    needs_user_action=True,
                    user_action_message=user_action_message,
                )

            # Stage 4: Click Generate Prize Coupon (DOM first -> Stagehand fallback)
            stage_reached = "Stage 4 (Click Generate Prize Coupon)"
            click_res = await click_generate_coupon_dom(page)
            logger.step("Stage 4 DOM Submit Click", str(click_res))
            submitted = bool(click_res.get("clicked"))

            if not submitted and sh is not None:
                used_stagehand_fallback = True
                act_sub = await sh.act("Click the 'Generate prize coupon' submit button.", page=page)
                submitted = bool(getattr(getattr(act_sub, "data", act_sub), "success", False))
                logger.step("Stage 4 Stagehand Submit Fallback", format_act_result(act_sub))

            # Stage 5: Wait for generated prize coupon / result & capture screenshot!
            stage_reached = "Stage 5 (Capture Generated Prize Coupon Screenshot)"
            outcome = await wait_for_coupon_result_dom(
                page,
                previous_history_count=prev_history_count,
                timeout_s=20.0,
            )
            logger.section("Stage 5 Post-Submit DOM Outcome", json.dumps(outcome, indent=2, ensure_ascii=False))

            coupon_generated = outcome.get("status") == "coupon_generated"
            coupon_code = str(outcome.get("couponCode") or "")
            result_text = str(outcome.get("resultText") or outcome.get("errorText") or "")

            coupon_shot = await capture_portal_screenshot(
                page,
                screenshot_dir,
                prefix="prize_coupon_result" if coupon_generated else "prize_submission_result",
                full_page=True,
            )
            coupon_screenshot_path = str(coupon_shot.resolve())
            screenshots_taken.append(coupon_screenshot_path)
            logger.step("Stage 5 Coupon Screenshot", f"Saved generated result screenshot: {coupon_screenshot_path}")

            final_url = await _get_page_url(page)
            stage_reached = (
                "Stage 5 (Prize Coupon Generated & Screenshot Saved)"
                if coupon_generated
                else "Stage 5 (Submitted & Result Screenshot Saved)"
            )
            logger.footer(
                {
                    "Status": "COUPON GENERATED" if coupon_generated else outcome.get("status", "SUBMITTED"),
                    "Coupon Code": coupon_code or "(see screenshot)",
                    "Stagehand Engine": engine_label,
                    "Stagehand Fallback Used": str(used_stagehand_fallback),
                    "Coupon Screenshot": coupon_screenshot_path,
                    "Log File": str(logger.log_path.resolve()),
                }
            )
            return LotteryRunResult(
                url=url,
                final_url=final_url,
                mode=mode,
                stage_reached=stage_reached,
                log_file=str(logger.log_path.resolve()),
                archive_log_file=str(logger.archive_path.resolve()) if logger.archive_path else None,
                screenshots_taken=screenshots_taken,
                coupon_screenshot_path=coupon_screenshot_path,
                filled_fields=filled_fields,
                bill_date_result=bill_date_result,
                dom_scan=await scan_ird_portal_dom(page),
                used_stagehand_fallback=used_stagehand_fallback,
                submitted=submitted,
                coupon_generated=coupon_generated,
                coupon_code=coupon_code,
                result_text=result_text,
            )
    except Exception as exc:
        logger.error(stage_reached, exc)
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fast Playwright DOM Scanner + Stagehand agent for https://prize.ird.gov.np/ "
            "with per-run logging and generated prize coupon screenshot capture."
        )
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--observe-only",
        action="store_true",
        help="Inspect all portal sections with Stagehand .observe() + DOM scanner and fill form WITHOUT clicking Generate Prize Coupon.",
    )
    mode_group.add_argument(
        "--fill-only",
        action="store_true",
        help="(Default) Fill the Enroll Bill form via DOM scanner + Stagehand fallback and save screenshot WITHOUT clicking Generate Prize Coupon.",
    )
    mode_group.add_argument(
        "--submit",
        action="store_true",
        help="Actually click 'Generate prize coupon' after filling the form and save the generated coupon screenshot.",
    )
    parser.add_argument("--bill-number", default="", help="Bill number")
    parser.add_argument("--seller-pan", default="", help="Seller 9-digit PAN number")
    parser.add_argument("--bill-date", default="", help="Bill date (AD e.g. 2026-12-15 or BS e.g. 2083-09-01)")
    parser.add_argument("--total-amount", default="", help="Bill total amount")
    parser.add_argument("--name", default="", help="Payer full name")
    parser.add_argument("--mobile", default="", help="Payer mobile number")
    parser.add_argument("--address", default="", help="Payer address")
    parser.add_argument(
        "--payment-method",
        choices=["cash", "electronic"],
        default="cash",
        help="How the bill was paid (default: cash).",
    )
    parser.add_argument(
        "--language",
        choices=["en", "ne"],
        default="en",
        help="Portal UI language (default: en).",
    )
    parser.add_argument("--headless", action="store_true", help="Run Chromium in headless mode.")
    parser.add_argument(
        "--provider",
        choices=["google", "openrouter"],
        default="google",
        help="Stagehand LLM provider for observe/fallback (default: google).",
    )
    parser.add_argument(
        "--screenshot-dir",
        default=str(DEFAULT_SCREENSHOT_DIR),
        help=f"Directory to save screenshots (default: {DEFAULT_SCREENSHOT_DIR.name})",
    )
    parser.add_argument(
        "--log-file",
        default=str(DEFAULT_RUN_LOG_PATH),
        help=f"Path to latest run log file (default: {DEFAULT_RUN_LOG_PATH.name})",
    )
    parser.add_argument(
        "--dom-report",
        default=str(DEFAULT_DOM_REPORT_PATH),
        help=f"Path to save JSON DOM observation report in --observe-only mode (default: {DEFAULT_DOM_REPORT_PATH.name})",
    )
    parser.add_argument(
        "--captcha-wait-seconds",
        type=float,
        default=120.0,
        help="Seconds to wait in visible mode for manual Turnstile completion before submitting (default: 120).",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> LotteryRunResult:
    args = build_arg_parser().parse_args(argv)

    submission: Optional[LotterySubmission] = None
    if any(
        [
            args.bill_number,
            args.seller_pan,
            args.bill_date,
            args.total_amount,
            args.name,
            args.mobile,
            args.address,
        ]
    ):
        submission = LotterySubmission(
            bill_number=args.bill_number,
            seller_pan_no=args.seller_pan,
            bill_date=args.bill_date,
            billed_total_amount=args.total_amount,
            payer_name=args.name,
            mobile_number=args.mobile,
            address=args.address,
            payment_method=args.payment_method,
            language=args.language,
        )

    if args.observe_only:
        result = asyncio.run(
            observe_ird_portal_with_stagehand(
                submission=submission,
                headless=args.headless,
                primary_llm_provider=args.provider,
                screenshot_dir=args.screenshot_dir,
                log_file=args.log_file,
                dom_report_file=args.dom_report,
            )
        )
    else:
        if submission is None:
            raise ValueError(
                "Provide bill and payer details (--bill-number, --seller-pan, --bill-date, "
                "--total-amount, --name, --mobile, --address) or pass --observe-only."
            )
        result = asyncio.run(
            submit_ird_lottery_bill(
                submission=submission,
                submit=bool(args.submit),
                headless=args.headless,
                primary_llm_provider=args.provider,
                wait_for_human_captcha_seconds=args.captcha_wait_seconds,
                screenshot_dir=args.screenshot_dir,
                log_file=args.log_file,
            )
        )

    print("\n=== IRD Lottery Portal Result ===")
    print(f"Stage Reached    : {result.stage_reached}")
    print(f"Submitted        : {result.submitted}")
    print(f"Coupon Generated : {result.coupon_generated}")
    if result.coupon_code:
        print(f"Coupon Code      : {result.coupon_code}")
    if result.coupon_screenshot_path:
        print(f"Coupon Screenshot: {result.coupon_screenshot_path}")
    if result.needs_user_action:
        print(f"User Action      : {result.user_action_message}")
    print(f"Run Log          : {result.log_file}")
    if result.archive_log_file:
        print(f"Archive Log      : {result.archive_log_file}")
    return result


if __name__ == "__main__":
    main()
