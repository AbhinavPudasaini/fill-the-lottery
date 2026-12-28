from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional, Union

IRD_PRIZE_URL = "https://prize.ird.gov.np/"

LanguageCode = Literal["en", "ne"]
PaymentMethod = Literal["cash", "electronic"]
PortalTab = Literal["enroll", "history", "winners"]

_DEVANAGARI_TO_ASCII = str.maketrans("०१२३४५६७८९", "0123456789")

_AD_MONTH_MAP: dict[str, int] = {
    "jan": 0, "january": 0,
    "feb": 1, "february": 1,
    "mar": 2, "march": 2,
    "apr": 3, "april": 3,
    "may": 4,
    "jun": 5, "june": 5,
    "jul": 6, "july": 6,
    "aug": 7, "august": 7,
    "sep": 8, "sept": 8, "september": 8,
    "oct": 9, "october": 9,
    "nov": 10, "november": 10,
    "dec": 11, "december": 11,
}

_BS_MONTH_MAP: dict[str, int] = {
    # Devanagari names (exact IRD calendar options)
    "बैशाख": 0, "वैशाख": 0,
    "जेठ": 1, "ज्येष्ठ": 1,
    "असार": 2, "आषाढ": 2,
    "श्रावण": 3, "साउन": 3,
    "भाद्र": 4, "भदौ": 4,
    "आश्विन": 5, "असोज": 5,
    "कार्तिक": 6, "कात्तिक": 6,
    "मंसिर": 7, "मङ्सिर": 7, "मार्ग": 7,
    "पौष": 8, "पुस": 8, "पुष": 8,
    "माघ": 9,
    "फाल्गुण": 10, "फागुन": 10, "फाल्गुन": 10,
    "चैत्र": 11, "चैत": 11,
    # Romanized BS month names
    "baisakh": 0, "baishakh": 0, "vaisakh": 0,
    "jestha": 1, "jeth": 1,
    "asar": 2, "ashar": 2, "ashadh": 2, "ashad": 2,
    "shrawan": 3, "srawan": 3, "saun": 3, "shravan": 3,
    "bhadra": 4, "bhadau": 4,
    "ashwin": 5, "asoj": 5, "ashoj": 5, "aswin": 5,
    "kartik": 6, "kattik": 6,
    "mangsir": 7, "mansir": 7, "marga": 7,
    "poush": 8, "pus": 8, "push": 8, "paush": 8,
    "magh": 9,
    "falgun": 10, "fagun": 10, "phalgun": 10,
    "chaitra": 11, "chait": 11,
}


@dataclass(frozen=True)
class ParsedBillDate:
    calendar: Literal["ad", "bs"]
    year: int
    month_index: int  # 0-based (0..11) to match IRD <select> option values
    day: int
    raw: str

    @property
    def month_1based(self) -> int:
        return self.month_index + 1

    @property
    def iso_like(self) -> str:
        return f"{self.year:04d}-{self.month_1based:02d}-{self.day:02d} ({self.calendar.upper()})"


def to_ascii_digits(text: str) -> str:
    return (text or "").translate(_DEVANAGARI_TO_ASCII)


def normalize_pan_number(raw: Optional[str]) -> str:
    digits = re.sub(r"\D+", "", to_ascii_digits(raw or ""))
    return digits


def normalize_mobile_number(raw: Optional[str]) -> str:
    digits = re.sub(r"\D+", "", to_ascii_digits(raw or ""))
    if len(digits) == 13 and digits.startswith("977"):
        digits = digits[3:]
    elif len(digits) == 14 and digits.startswith("0977"):
        digits = digits[4:]
    return digits


def normalize_total_amount(raw: Optional[Union[str, int, float]]) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bool):
        return ""
    if isinstance(raw, int):
        return str(raw)
    if isinstance(raw, float):
        if raw.is_integer():
            return str(int(raw))
        return f"{raw:.2f}".rstrip("0").rstrip(".")
    cleaned = to_ascii_digits(str(raw)).strip()
    cleaned = re.sub(r"(?i)\b(?:npr|rs\.?|rupees?)\b", "", cleaned)
    cleaned = cleaned.replace(",", "").strip()
    match = re.search(r"\d+(?:\.\d+)?", cleaned)
    return match.group(0) if match else cleaned


def parse_bill_date(raw_date: Optional[str]) -> Optional[ParsedBillDate]:
    """Parse AD or BS bill date strings into `ParsedBillDate` matching IRD's 0-based month select.

    Supported examples:
      - AD ISO/slash: '2026-12-20', '2026/12/20', '20-12-2026', '20/12/2026'
      - AD text:      'Dec 20, 2026', '20 December 2026'
      - BS ISO/slash: '2083-09-05', '२०८३/०९/०५'
      - BS text:      'वि.सं. २०८३ पौष ५', '2083 Poush 5', '2082-12-15'
    """
    raw = (raw_date or "").strip()
    if not raw:
        return None
    ascii_text = to_ascii_digits(raw)
    low = ascii_text.lower()

    # 1. Explicit Devanagari or Romanized BS month name + year + day
    for m_name, m_idx in _BS_MONTH_MAP.items():
        if m_name in low or m_name in raw:
            nums = [int(n) for n in re.findall(r"\d+", ascii_text)]
            year = next((n for n in nums if 2000 <= n <= 2150), None)
            day = next((n for n in nums if 1 <= n <= 32 and n != year), None)
            if year is not None and day is not None:
                return ParsedBillDate("bs", year, m_idx, day, raw)

    # 2. Explicit AD month name: "Dec 20, 2026" or "20 Dec 2026"
    ad_months = "|".join(sorted(_AD_MONTH_MAP.keys(), key=len, reverse=True))
    m_ad1 = re.search(
        rf"\b({ad_months})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(20\d{{2}})\b",
        low,
    )
    if m_ad1:
        month_idx = _AD_MONTH_MAP[m_ad1.group(1)]
        day = int(m_ad1.group(2))
        year = int(m_ad1.group(3))
        if 1 <= day <= 31:
            return ParsedBillDate("ad", year, month_idx, day, raw)

    m_ad2 = re.search(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({ad_months})\.?,?\s+(20\d{{2}})\b",
        low,
    )
    if m_ad2:
        day = int(m_ad2.group(1))
        month_idx = _AD_MONTH_MAP[m_ad2.group(2)]
        year = int(m_ad2.group(3))
        if 1 <= day <= 31:
            return ParsedBillDate("ad", year, month_idx, day, raw)

    # 3. Numeric YYYY-MM-DD or YYYY/MM/DD or YYYY.MM.DD (auto-detects BS if year >= 2070)
    m_ymd = re.search(r"\b(20\d{2})[-/.](\d{1,2})[-/.](\d{1,2})\b", ascii_text)
    if m_ymd:
        year, month, day = int(m_ymd.group(1)), int(m_ymd.group(2)), int(m_ymd.group(3))
        cal: Literal["ad", "bs"] = "bs" if year >= 2070 else "ad"
        max_day = 32 if cal == "bs" else 31
        if 1 <= month <= 12 and 1 <= day <= max_day:
            return ParsedBillDate(cal, year, month - 1, day, raw)

    # 4. Numeric DD-MM-YYYY or MM-DD-YYYY (Nepal bills are predominantly DD-MM-YYYY)
    m_dmy = re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](20\d{2})\b", ascii_text)
    if m_dmy:
        first, second, year = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        cal = "bs" if year >= 2070 else "ad"
        max_day = 32 if cal == "bs" else 31
        if first > 12 and 1 <= second <= 12 and first <= max_day:
            day, month = first, second
        elif second > 12 and 1 <= first <= 12 and second <= max_day:
            month, day = first, second
        elif 1 <= second <= 12 and 1 <= first <= max_day:
            day, month = first, second
        else:
            return None
        return ParsedBillDate(cal, year, month - 1, day, raw)

    return None


# ---------------------------------------------------------------------------
# Fast Single-Call Playwright DOM Scanner (0 LLM Calls)
# ---------------------------------------------------------------------------
async def wait_for_ird_portal_ready(page: Any, *, timeout_s: float = 15.0) -> dict[str, Any]:
    """Wait until the React SPA on `https://prize.ird.gov.np/` renders its tabs & workspace."""
    deadline = asyncio.get_event_loop().time() + timeout_s
    last_state: dict[str, Any] = {"ready": False}
    while asyncio.get_event_loop().time() < deadline:
        try:
            state = await page.evaluate(
                """(() => {
                    const root = document.querySelector('#root');
                    const tabs = document.querySelectorAll('button.portal-tab').length;
                    const langBtns = document.querySelectorAll('.language-switcher button').length;
                    const form = Boolean(document.querySelector('form.claim-form-card'));
                    const paymentCards = document.querySelectorAll('button.payment-method-card').length;
                    const ready = Boolean(root && tabs >= 2 && langBtns >= 2);
                    return {
                        ready,
                        url: window.location.href,
                        title: document.title || '',
                        tabs,
                        langBtns,
                        hasForm: form,
                        paymentCards,
                    };
                })()"""
            )
            if isinstance(state, dict):
                last_state = state
                if state.get("ready"):
                    return state
        except Exception:
            pass
        await asyncio.sleep(0.25)
    return last_state


async def scan_ird_portal_dom(page: Any) -> dict[str, Any]:
    """Scan all sections of `https://prize.ird.gov.np/` in a single DOM evaluation (0 LLM calls).

    Covers:
      - Language switcher (Nepali / English)
      - Portal navigation tabs (Enroll Bill, Enrollment History, Winner List)
      - Payment method radio cards (Cash, Electronic QR/Card)
      - Bill Details & Payer Details inputs (excluding honeypot `company_website`)
      - Bill Date picker trigger (`button.nepali-date-trigger`)
      - Cloudflare Turnstile security verification state (read-only)
      - Generate Prize Coupon submit button (`button[type="submit"].primary-button`)
      - Any visible validation errors or coupon result cards
    """
    js = """
    (() => {
        const norm = (s) => (s || '').replace(/\\s+/g, ' ').trim();
        const isVisible = (el) => {
            if (!el) return false;
            const st = window.getComputedStyle(el);
            if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity || '1') === 0) return false;
            const r = el.getBoundingClientRect();
            return r.width > 0 && r.height > 0;
        };

        const root = document.querySelector('#root') || document.body;

        // 1. Language Switcher
        const langButtons = Array.from(root.querySelectorAll('.language-switcher button')).map((b, idx) => {
            const text = norm(b.innerText);
            const active = b.className.includes('active') || b.getAttribute('aria-pressed') === 'true';
            const code = text.toLowerCase().includes('english') ? 'en' : 'ne';
            return { idx, code, text, active, visible: isVisible(b) };
        });
        const activeLanguage = (langButtons.find(b => b.active) || {}).code || 'ne';

        // 2. Portal Tabs (Enroll Bill, Enrollment History, Winner List)
        const portalTabs = Array.from(root.querySelectorAll('nav.portal-menu button.portal-tab')).map((b, idx) => {
            const text = norm(b.innerText);
            const active = b.className.includes('portal-tab-active') || b.getAttribute('aria-current') === 'page';
            const countEl = b.querySelector('.portal-tab-count');
            let key = 'other';
            const low = text.toLowerCase();
            if (idx === 0 || low.includes('enroll bill') || text.includes('बिल दर्ता')) key = 'enroll';
            else if (idx === 1 || low.includes('history') || text.includes('इतिहास')) key = 'history';
            else if (idx === 2 || low.includes('winner') || text.includes('विजेता')) key = 'winners';
            return {
                idx,
                key,
                text,
                countText: countEl ? norm(countEl.innerText) : '',
                active,
                visible: isVisible(b),
            };
        });

        // 3. Payment Method Cards (Cash vs Electronic QR/Card)
        const paymentMethods = Array.from(root.querySelectorAll('button.payment-method-card')).map((b, idx) => {
            const text = norm(b.innerText);
            const low = text.toLowerCase();
            const key = (idx === 0 || low.startsWith('cash') || text.startsWith('नगद')) ? 'cash' : 'electronic';
            const active = b.className.includes('payment-method-card-active') || b.getAttribute('aria-checked') === 'true';
            return { idx, key, text, active, visible: isVisible(b) };
        });

        // 4. Form Inputs (Enroll Bill form)
        const form = root.querySelector('form.claim-form-card');
        const fields = {};
        if (form) {
            for (const el of Array.from(form.querySelectorAll('input, textarea, select'))) {
                const name = el.getAttribute('name') || '';
                if (!name || name === 'company_website' || name === 'cf-turnstile-response') continue;
                const labelEl = el.closest('label');
                const labelText = labelEl ? norm(labelEl.querySelector('span')?.innerText || labelEl.innerText) : '';
                fields[name] = {
                    name,
                    type: el.getAttribute('type') || el.tagName.toLowerCase(),
                    label: labelText,
                    value: el.value || '',
                    required: Boolean(el.required),
                    pattern: el.getAttribute('pattern') || '',
                    maxLength: el.getAttribute('maxlength') || '',
                    ariaInvalid: el.getAttribute('aria-invalid') || '',
                    visible: isVisible(el),
                    disabled: Boolean(el.disabled),
                };
            }
        }

        // 5. Bill Date Picker Trigger
        const dateTrigger = form ? form.querySelector('button.nepali-date-trigger') : null;
        const billDateField = dateTrigger ? {
            present: true,
            visible: isVisible(dateTrigger),
            text: norm(dateTrigger.innerText),
            ariaLabel: dateTrigger.getAttribute('aria-label') || '',
            ariaExpanded: dateTrigger.getAttribute('aria-expanded') || 'false',
            ariaInvalid: dateTrigger.getAttribute('aria-invalid') || 'false',
        } : { present: false, visible: false, text: '' };

        // 6. Cloudflare Turnstile (read-only status check)
        const turnstileInput = root.querySelector('input[name="cf-turnstile-response"]');
        const turnstileSection = root.querySelector('.turnstile-verification');
        const turnstile = {
            present: Boolean(turnstileInput || turnstileSection),
            tokenPresent: Boolean(turnstileInput && (turnstileInput.value || '').trim().length > 0),
            hintText: turnstileSection ? norm(turnstileSection.innerText) : '',
        };

        // 7. Submit Button (Generate prize coupon)
        const submitBtn = form ? form.querySelector('button[type="submit"].primary-button, button[type="submit"]') : null;
        const submitButton = submitBtn ? {
            present: true,
            visible: isVisible(submitBtn),
            disabled: Boolean(submitBtn.disabled),
            text: norm(submitBtn.innerText),
            className: submitBtn.className || '',
        } : { present: false, visible: false, disabled: true, text: '' };

        // 8. Validation / Error Messages
        const validationErrors = [];
        if (form) {
            for (const err of Array.from(form.querySelectorAll('[role="alert"], .field-error, .error-message, .text-destructive, [aria-invalid="true"]'))) {
                if (err.tagName.toLowerCase() === 'input' || err.tagName.toLowerCase() === 'button') {
                    const name = err.getAttribute('name') || err.getAttribute('aria-label') || 'field';
                    validationErrors.push(`invalid:${name}`);
                } else if (isVisible(err)) {
                    const txt = norm(err.innerText);
                    if (txt) validationErrors.push(txt);
                }
            }
        }

        // 9. Electronic notice or workspace summary
        const workspace = root.querySelector('.portal-workspace');
        return {
            url: window.location.href,
            title: document.title || '',
            activeLanguage,
            languageSwitcher: langButtons,
            portalTabs,
            paymentMethods,
            hasForm: Boolean(form && isVisible(form)),
            fields,
            billDateField,
            turnstile,
            submitButton,
            validationErrors: [...new Set(validationErrors)],
            workspaceSummary: workspace ? norm(workspace.innerText).slice(0, 600) : '',
        };
    })()
    """
    res = await page.evaluate(js)
    return res if isinstance(res, dict) else {}


# ---------------------------------------------------------------------------
# Fast Deterministic Section & Language Controls (0 LLM Calls)
# ---------------------------------------------------------------------------
async def switch_language_dom(page: Any, language: LanguageCode) -> dict[str, Any]:
    """Switch the IRD portal between English (`'en'`) and Nepali (`'ne'`) in 1 DOM call."""
    js = f"""
    (() => {{
        const target = {json.dumps(language)};
        const norm = (s) => (s || '').replace(/\\s+/g, ' ').trim().toLowerCase();
        const buttons = Array.from(document.querySelectorAll('.language-switcher button'));
        for (const btn of buttons) {{
            const txt = norm(btn.innerText);
            const isTarget = target === 'en' ? txt.includes('english') : !txt.includes('english');
            if (isTarget) {{
                const already = btn.className.includes('active') || btn.getAttribute('aria-pressed') === 'true';
                if (!already) btn.click();
                return {{ switched: true, alreadyActive: already, target, text: btn.innerText.trim() }};
            }}
        }}
        return {{ switched: false, target, reason: 'language_button_not_found' }};
    }})()
    """
    res = await page.evaluate(js)
    await asyncio.sleep(0.25)
    return res if isinstance(res, dict) else {"switched": False}


async def select_portal_tab_dom(page: Any, tab: PortalTab) -> dict[str, Any]:
    """Click one of the 3 portal tabs (`'enroll'`, `'history'`, `'winners'`) deterministically."""
    tab_index = {"enroll": 0, "history": 1, "winners": 2}[tab]
    js = f"""
    (() => {{
        const idx = {tab_index};
        const tabs = Array.from(document.querySelectorAll('nav.portal-menu button.portal-tab'));
        const btn = tabs[idx];
        if (!btn) return {{ clicked: false, reason: 'tab_not_found', count: tabs.length }};
        const already = btn.className.includes('portal-tab-active') || btn.getAttribute('aria-current') === 'page';
        if (!already) btn.click();
        return {{ clicked: true, alreadyActive: already, text: (btn.innerText || '').replace(/\\s+/g, ' ').trim() }};
    }})()
    """
    res = await page.evaluate(js)
    await asyncio.sleep(0.25)
    return res if isinstance(res, dict) else {"clicked": False}


async def select_payment_method_dom(page: Any, method: PaymentMethod) -> dict[str, Any]:
    """Select `'cash'` or `'electronic'` on the Enroll Bill payment method selector."""
    card_index = 0 if method == "cash" else 1
    js = f"""
    (() => {{
        const idx = {card_index};
        const cards = Array.from(document.querySelectorAll('button.payment-method-card'));
        const card = cards[idx];
        if (!card) return {{ clicked: false, reason: 'payment_card_not_found', count: cards.length }};
        const already = card.className.includes('payment-method-card-active') || card.getAttribute('aria-checked') === 'true';
        if (!already) card.click();
        return {{ clicked: true, alreadyActive: already, method: {json.dumps(method)}, text: (card.innerText || '').replace(/\\s+/g, ' ').trim() }};
    }})()
    """
    res = await page.evaluate(js)
    await asyncio.sleep(0.25)
    return res if isinstance(res, dict) else {"clicked": False}


# ---------------------------------------------------------------------------
# Fast Deterministic Bill Date Picker (Supports BOTH AD & BS Dates, 0 LLM Calls)
# ---------------------------------------------------------------------------
async def select_bill_date_dom(
    page: Any,
    raw_date: str,
    *,
    restore_language: Optional[LanguageCode] = "en",
) -> dict[str, Any]:
    """Select a bill date in IRD's custom `.nepali-date-picker` dialog.

    - If `raw_date` is an AD date (year < 2070, e.g. `2026-12-15` or `Dec 15, 2026`),
      temporarily uses English mode where the calendar dropdowns are AD year/month/day.
    - If `raw_date` is a BS date (year >= 2070, e.g. `2083-09-01` or `२०८३ पौष १`),
      temporarily uses Nepali mode where the calendar dropdowns are BS year/month/day.
    """
    parsed = parse_bill_date(raw_date)
    if parsed is None:
        return {"selected": False, "reason": f"could_not_parse_date: {raw_date!r}"}

    needed_lang: LanguageCode = "ne" if parsed.calendar == "bs" else "en"
    await switch_language_dom(page, needed_lang)

    # Open date picker popover
    opened = await page.evaluate(
        """(() => {
            const form = document.querySelector('form.claim-form-card') || document;
            const trigger = form.querySelector('button.nepali-date-trigger');
            if (!trigger) return { opened: false, reason: 'date_trigger_not_found' };
            if (trigger.getAttribute('aria-expanded') !== 'true') {
                trigger.click();
            }
            return { opened: true, beforeText: (trigger.innerText || '').trim() };
        })()"""
    )
    if not isinstance(opened, dict) or not opened.get("opened"):
        return {"selected": False, "reason": "date_trigger_not_found", "parsed": parsed.iso_like}

    await asyncio.sleep(0.2)

    # Set Year and Month selects using native HTMLSelectElement value setter for React
    select_res = await page.evaluate(
        f"""(() => {{
            const targetYear = {json.dumps(str(parsed.year))};
            const targetMonth = {json.dumps(str(parsed.month_index))};
            const popover = document.querySelector('.nepali-calendar-popover');
            if (!popover) return {{ ok: false, reason: 'calendar_popover_not_open' }};
            const selects = Array.from(popover.querySelectorAll('.nepali-calendar-selects select'));
            if (selects.length < 2) return {{ ok: false, reason: 'calendar_selects_missing', count: selects.length }};
            const monthSel = selects[0];
            const yearSel = selects[1];

            const setSelect = (sel, val) => {{
                const hasOpt = Array.from(sel.options).some(o => o.value === val);
                if (!hasOpt) {{
                    return {{
                        ok: false,
                        available: Array.from(sel.options).map(o => ({{ value: o.value, text: o.text }})),
                    }};
                }}
                const proto = window.HTMLSelectElement && window.HTMLSelectElement.prototype;
                const desc = proto ? Object.getOwnPropertyDescriptor(proto, 'value') : null;
                if (desc && typeof desc.set === 'function') {{
                    desc.set.call(sel, val);
                }} else {{
                    sel.value = val;
                }}
                sel.dispatchEvent(new Event('change', {{ bubbles: true }}));
                sel.dispatchEvent(new Event('input', {{ bubbles: true }}));
                return {{ ok: true, value: sel.value }};
            }};

            const yRes = setSelect(yearSel, targetYear);
            if (!yRes.ok) return {{ ok: false, reason: 'year_not_in_calendar_options', targetYear, availableYears: yRes.available }};
            const mRes = setSelect(monthSel, targetMonth);
            if (!mRes.ok) return {{ ok: false, reason: 'month_not_in_calendar_options', targetMonth, availableMonths: mRes.available }};
            return {{ ok: true, year: yearSel.value, month: monthSel.value }};
        }})()"""
    )
    if not isinstance(select_res, dict) or not select_res.get("ok"):
        if restore_language and restore_language != needed_lang:
            await switch_language_dom(page, restore_language)
        return {"selected": False, "parsed": parsed.iso_like, **(select_res if isinstance(select_res, dict) else {})}

    await asyncio.sleep(0.2)

    # Click the exact day button inside the calendar grid
    day_res = await page.evaluate(
        f"""(() => {{
            const targetDay = {parsed.day};
            const devMap = {{'०':'0','१':'1','२':'2','३':'3','४':'4','५':'5','६':'6','७':'7','८':'8','९':'9'}};
            const toAscii = (s) => (s || '').replace(/[०-९]/g, ch => devMap[ch] || ch).trim();
            const popover = document.querySelector('.nepali-calendar-popover');
            if (!popover) return {{ clicked: false, reason: 'calendar_popover_closed_early' }};
            const days = Array.from(popover.querySelectorAll('button.nepali-calendar-day'));
            for (const btn of days) {{
                const num = parseInt(toAscii(btn.innerText || ''), 10);
                if (num === targetDay) {{
                    if (btn.disabled) {{
                        return {{
                            clicked: false,
                            reason: 'date_day_disabled_in_calendar',
                            day: targetDay,
                            ariaLabel: btn.getAttribute('aria-label') || '',
                        }};
                    }}
                    btn.click();
                    return {{
                        clicked: true,
                        day: targetDay,
                        ariaLabel: btn.getAttribute('aria-label') || '',
                    }};
                }}
            }}
            return {{ clicked: false, reason: 'day_button_not_found', day: targetDay, availableCount: days.length }};
        }})()"""
    )

    await asyncio.sleep(0.2)
    if restore_language and restore_language != needed_lang:
        await switch_language_dom(page, restore_language)

    after_text = await page.evaluate(
        """(() => {
            const trigger = document.querySelector('form.claim-form-card button.nepali-date-trigger');
            return trigger ? (trigger.innerText || '').replace(/\\s+/g, ' ').trim() : '';
        })()"""
    )

    clicked = isinstance(day_res, dict) and bool(day_res.get("clicked"))
    return {
        "selected": clicked,
        "parsed": parsed.iso_like,
        "display_text": after_text,
        **(day_res if isinstance(day_res, dict) else {}),
    }


# ---------------------------------------------------------------------------
# Fast Deterministic Form Filler (React-Safe Native Value Setter, 0 LLM Calls)
# ---------------------------------------------------------------------------
async def fill_enroll_bill_inputs_dom(
    page: Any,
    *,
    bill_number: str,
    seller_pan_no: str,
    billed_total_amount: str,
    payer_name: str,
    mobile_number: str,
    address: str,
) -> dict[str, Any]:
    """Fill all 6 text inputs in IRD's Enroll Bill form in a single React-safe DOM evaluation."""
    field_values = {
        "bill_number": (bill_number or "").strip(),
        "seller_pan_no": normalize_pan_number(seller_pan_no),
        "billed_total_amount": normalize_total_amount(billed_total_amount),
        "name": (payer_name or "").strip(),
        "mobile_number": normalize_mobile_number(mobile_number),
        "address": (address or "").strip(),
    }

    js = f"""
    (() => {{
        const values = {json.dumps(field_values)};
        const form = document.querySelector('form.claim-form-card');
        if (!form) {{
            return {{ ok: false, reason: 'enroll_form_not_found', fields: {{}} }};
        }}

        const proto = window.HTMLInputElement && window.HTMLInputElement.prototype;
        const desc = proto ? Object.getOwnPropertyDescriptor(proto, 'value') : null;
        const setNativeValue = (el, val) => {{
            el.focus();
            if (desc && typeof desc.set === 'function') {{
                desc.set.call(el, val);
            }} else {{
                el.value = val;
            }}
            el.dispatchEvent(new Event('input', {{ bubbles: true }}));
            el.dispatchEvent(new Event('change', {{ bubbles: true }}));
            el.dispatchEvent(new Event('blur', {{ bubbles: true }}));
        }};

        const results = {{}};
        let allOk = true;
        for (const [name, targetVal] of Object.entries(values)) {{
            const input = form.querySelector(`input[name="${{name}}"]`);
            if (!input) {{
                results[name] = {{ found: false, filled: false, expected: targetVal, actual: '' }};
                allOk = false;
                continue;
            }}
            if (!targetVal) {{
                results[name] = {{ found: true, filled: false, skippedEmpty: true, expected: targetVal, actual: input.value || '' }};
                allOk = false;
                continue;
            }}
            setNativeValue(input, targetVal);
            const actual = input.value || '';
            const matched = actual === targetVal;
            results[name] = {{
                found: true,
                filled: matched,
                expected: targetVal,
                actual,
                ariaInvalid: input.getAttribute('aria-invalid') || '',
            }};
            if (!matched) allOk = false;
        }}

        return {{ ok: allOk, fields: results }};
    }})()
    """
    res = await page.evaluate(js)
    return res if isinstance(res, dict) else {"ok": False, "reason": "eval_failed", "fields": {}}


# ---------------------------------------------------------------------------
# Turnstile Status Check (Read-Only) & Submit Button Click
# ---------------------------------------------------------------------------
async def check_submit_readiness_dom(page: Any) -> dict[str, Any]:
    """Check whether the form is ready to submit and whether Turnstile verification is pending.

    NEVER interacts with, clicks, or bypasses the Cloudflare Turnstile widget.
    """
    js = """
    (() => {
        const norm = (s) => (s || '').replace(/\\s+/g, ' ').trim();
        const form = document.querySelector('form.claim-form-card');
        if (!form) {
            return { formPresent: false, readyToSubmit: false, turnstilePresent: false, turnstileVerified: false };
        }
        const submitBtn = form.querySelector('button[type="submit"].primary-button, button[type="submit"]');
        const turnstileInput = form.querySelector('input[name="cf-turnstile-response"]');
        const turnstileBox = form.querySelector('.turnstile-verification');
        const token = turnstileInput ? (turnstileInput.value || '').trim() : '';
        const invalidFields = Array.from(form.querySelectorAll('[aria-invalid="true"]'))
            .map(el => el.getAttribute('name') || el.getAttribute('aria-label') || el.tagName.toLowerCase());
        const emptyRequired = Array.from(form.querySelectorAll('input[required]'))
            .filter(el => !(el.value || '').trim())
            .map(el => el.getAttribute('name') || '');

        const btnPresent = Boolean(submitBtn);
        const btnDisabled = submitBtn ? Boolean(submitBtn.disabled) : true;
        return {
            formPresent: true,
            submitButtonPresent: btnPresent,
            submitButtonDisabled: btnDisabled,
            submitButtonText: submitBtn ? norm(submitBtn.innerText) : '',
            turnstilePresent: Boolean(turnstileInput || turnstileBox),
            turnstileVerified: token.length > 0,
            invalidFields,
            emptyRequired,
            readyToSubmit: btnPresent && !btnDisabled && emptyRequired.length === 0,
        };
    })()
    """
    res = await page.evaluate(js)
    return res if isinstance(res, dict) else {"formPresent": False, "readyToSubmit": False}


async def click_generate_coupon_dom(page: Any) -> dict[str, Any]:
    """Click the 'Generate prize coupon' submit button ONLY if it is visible and enabled."""
    js = """
    (() => {
        const norm = (s) => (s || '').replace(/\\s+/g, ' ').trim();
        const form = document.querySelector('form.claim-form-card');
        if (!form) return { clicked: false, reason: 'form_not_found' };
        const btn = form.querySelector('button[type="submit"].primary-button, button[type="submit"]');
        if (!btn) return { clicked: false, reason: 'submit_button_not_found' };
        if (btn.disabled) {
            return { clicked: false, reason: 'submit_button_disabled', text: norm(btn.innerText) };
        }
        btn.scrollIntoView({ behavior: 'instant', block: 'center' });
        btn.click();
        return { clicked: true, text: norm(btn.innerText) };
    })()
    """
    res = await page.evaluate(js)
    return res if isinstance(res, dict) else {"clicked": False, "reason": "eval_failed"}


async def wait_for_coupon_result_dom(
    page: Any,
    *,
    previous_history_count: str = "0",
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Wait after clicking Generate Prize Coupon for a coupon card/modal, history increment, or error banner."""
    deadline = asyncio.get_event_loop().time() + timeout_s
    last_state: dict[str, Any] = {"detected": False, "status": "pending"}

    js = f"""
    (() => {{
        const prevCount = {json.dumps(previous_history_count)};
        const norm = (s) => (s || '').replace(/\\s+/g, ' ').trim();
        const isVisible = (el) => {{
            if (!el) return false;
            const st = window.getComputedStyle(el);
            if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity || '1') === 0) return false;
            const r = el.getBoundingClientRect();
            return r.width > 10 && r.height > 10;
        }};

        const root = document.querySelector('#root') || document.body;
        const bodyText = norm(root.innerText);
        const bodyLow = bodyText.toLowerCase();

        // Check if Enrollment History counter increased
        const countEl = root.querySelector('.portal-tab-count');
        const historyCount = countEl ? norm(countEl.innerText) : '';
        const historyIncremented = Boolean(historyCount && historyCount !== prevCount);

        // Look for visible dialogs, modals, coupon cards, or success sections
        const resultSelectors = [
            '[role="dialog"]:not(.nepali-calendar-popover)',
            '.coupon-card',
            '.prize-coupon',
            '.enrollment-success',
            '.claim-success',
            '.result-card',
            '.receipt-card',
            '[class*="coupon" i]',
            '[class*="success" i]',
        ];
        let resultElementText = '';
        let matchedSelector = '';
        for (const sel of resultSelectors) {{
            const candidates = Array.from(root.querySelectorAll(sel)).filter(isVisible);
            for (const el of candidates) {{
                const txt = norm(el.innerText);
                if (txt.length >= 10) {{
                    resultElementText = txt.slice(0, 1500);
                    matchedSelector = sel;
                    break;
                }}
            }}
            if (matchedSelector) break;
        }}

        // Look for visible error / alert banners
        const errSelectors = ['[role="alert"]', '.error-banner', '.alert-danger', '.text-destructive', '[class*="error" i]'];
        let errorText = '';
        for (const sel of errSelectors) {{
            const candidates = Array.from(root.querySelectorAll(sel)).filter(isVisible);
            for (const el of candidates) {{
                const txt = norm(el.innerText);
                if (txt.length >= 6 && txt.length <= 500) {{
                    errorText = txt;
                    break;
                }}
            }}
            if (errorText) break;
        }}

        // Check for coupon code patterns in visible result or body
        const couponKeywords = [
            'coupon number', 'coupon code', 'prize coupon', 'enrolled successfully',
            'successfully enrolled', 'कुपन नम्बर', 'सफलतापूर्वक', 'दर्ता भयो',
        ];
        const hasCouponSuccess = historyIncremented || couponKeywords.some(k => bodyLow.includes(k)) && Boolean(matchedSelector || historyIncremented);

        const codeMatch = (resultElementText || bodyText).match(/(?:coupon\\s*(?:no\\.?|number|code)|कुपन\\s*नम्बर)\\s*[:#-]?\\s*([A-Z0-9-]*\\d[A-Z0-9-]{{2,31}})/i);
        const couponCode = codeMatch ? codeMatch[1] : '';

        let status = 'pending';
        if (hasCouponSuccess || couponCode) {{
            status = 'coupon_generated';
        }} else if (errorText) {{
            status = 'error';
        }}

        return {{
            detected: status !== 'pending',
            status,
            couponCode,
            historyCount,
            historyIncremented,
            matchedSelector,
            resultText: resultElementText || errorText,
            errorText,
        }};
    }})()
    """

    while asyncio.get_event_loop().time() < deadline:
        try:
            state = await page.evaluate(js)
            if isinstance(state, dict):
                last_state = state
                if state.get("detected"):
                    return state
        except Exception as exc:
            last_state = {"detected": False, "status": "eval_error", "error": str(exc)}
        await asyncio.sleep(0.5)
    return last_state


async def capture_portal_screenshot(
    page: Any,
    output_dir: Union[str, Path],
    *,
    prefix: str = "prize_coupon",
    full_page: bool = True,
) -> Path:
    """Capture and save a timestamped PNG screenshot of the current page."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    shot_path = target_dir / f"{prefix}_{stamp}.png"
    await page.screenshot(path=str(shot_path), full_page=full_page)
    return shot_path
