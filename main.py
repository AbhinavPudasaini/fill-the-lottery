from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

from database import DEFAULT_DB_PATH, UserDatabase
from extractor import DEFAULT_GEMINI_MODEL, BillDetails, GeminiBillExtractor
from ird_lottery_agent import (
    DEFAULT_DOM_REPORT_PATH,
    DEFAULT_SCREENSHOT_DIR,
    observe_ird_portal_with_stagehand,
)
from ocr import (
    DEFAULT_OCR_CONFIDENCE_THRESHOLD,
    BillOCR,
    OCRResult,
    download_image,
    resolve_image_source,
)
from run_logger import DEFAULT_RUN_LOG_PATH
from workflow import BillWorkflow, WorkflowResult

DEFAULT_OUTPUT_PATH = Path(__file__).with_name("extracted_details.txt")


class User:
    """User model backed by SQLite."""

    def __init__(self, full_name: str, mobile_no: str, address: str) -> None:
        self.id: Optional[int] = None
        self.fullname = full_name
        self.mobile = mobile_no
        self.address = address

    def get_personal_details(self) -> Tuple[str, str, str]:
        return self.fullname, self.mobile, self.address

    def get_persoanl_details(self) -> Tuple[str, str, str]:
        return self.get_personal_details()

    def save_personal_details(
        self,
        db_path: Optional[Union[str, Path]] = None,
    ) -> int:
        database = UserDatabase(db_path=db_path or DEFAULT_DB_PATH)
        record = database.save_user(
            name=self.fullname,
            mobile_number=self.mobile,
            address=self.address,
            user_id=self.id,
        )
        self.id = record.id
        if self.id is None:
            raise RuntimeError("Failed to persist user in SQLite.")
        return self.id


class InvoiceProcessor:
    """Wrapper around BillOCR that resolves local paths or image URLs."""

    def __init__(self, ocr_engine: Optional[Any] = None) -> None:
        self._bill_ocr = BillOCR(ocr_engine=ocr_engine)

    def _download_image(self, image_url: str, destination: Path) -> str:
        return download_image(image_url, destination)

    def extract_with_confidence(self, image_source: Union[str, Path, bytes]) -> OCRResult:
        with resolve_image_source(image_source, downloader=self._download_image) as (
            image_path,
            _mime_type,
        ):
            return self._bill_ocr.extract(image_path)

    def process_image(
        self,
        image_source: Union[str, Path],
        output_path: Union[str, Path] = DEFAULT_OUTPUT_PATH,
    ) -> List[str]:
        ocr_result = self.extract_with_confidence(image_source)
        details = ocr_result.lines
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(
            "\n".join(details) + ("\n" if details else ""),
            encoding="utf-8",
        )
        return details


def _prompt_required(prompt_text: str) -> str:
    value = input(prompt_text).strip()
    if not value:
        raise ValueError(f"Input is required for: {prompt_text.strip()}")
    return value


def print_workflow_result(result: WorkflowResult) -> None:
    user = result.user
    extraction = result.extraction
    details = extraction.bill_details

    print("\n=== Saved User Details (SQLite) ===")
    print(f"User ID      : {user.id}")
    print(f"Name         : {user.name}")
    print(f"Mobile No.   : {user.mobile_number}")
    print(f"Address      : {user.address}")

    print("\n=== Extraction Route ===")
    print(f"OCR Lines    : {len(extraction.ocr_result.lines)}")
    print(f"OCR Avg Conf : {extraction.ocr_result.average_confidence:.2%}")
    print(f"Threshold    : {extraction.confidence_threshold:.2%}")
    if extraction.extraction_method == "ocr_then_llm":
        print("Method Used  : PaddleOCR -> Gemini LLM (structured output)")
    else:
        print("Method Used  : Low OCR confidence -> Gemini Vision LLM (structured output)")

    print("\n=== Extracted Bill Details ===")
    print(f"PAN Number   : {details.pan_number}")
    print(f"Bill Date    : {details.bill_date}")
    print(f"Bill No.     : {details.bill_number}")
    print(f"Total Amount : {details.total_amount}")
    print("\nStructured JSON:")
    print(details.model_dump_json(indent=2))

    if result.portal_result is not None:
        portal = result.portal_result
        print("\n=== IRD Prize Portal Submission ===")
        print(f"Stage Reached    : {portal.stage_reached}")
        print(f"Submitted        : {portal.submitted}")
        print(f"Coupon Generated : {portal.coupon_generated}")
        if portal.coupon_code:
            print(f"Coupon Code      : {portal.coupon_code}")
        if portal.coupon_screenshot_path:
            print(f"Coupon Screenshot: {portal.coupon_screenshot_path}")
        elif portal.screenshots_taken:
            print(f"Screenshots      : {', '.join(portal.screenshots_taken)}")
        if portal.needs_user_action:
            print(f"User Action      : {portal.user_action_message}")
        print(f"Run Log          : {portal.log_file}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Save user details to SQLite, run PaddleOCR on a bill image (file path or URL), "
            "extract structured bill details with Gemini via LangChain, and optionally submit "
            "the bill to https://prize.ird.gov.np/ via Playwright DOM Scanner + Stagehand."
        )
    )
    parser.add_argument("--name", help="User full name")
    parser.add_argument("--mobile", help="User mobile number")
    parser.add_argument("--address", help="User address")
    parser.add_argument(
        "--image",
        help="Path to a local bill image file (upload) or an HTTP(S) image URL",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=DEFAULT_OCR_CONFIDENCE_THRESHOLD,
        help=f"Minimum average OCR confidence (0.0-1.0) before falling back to Gemini Vision (default: {DEFAULT_OCR_CONFIDENCE_THRESHOLD})",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Gemini model name (default: GEMINI_MODEL env var or {DEFAULT_GEMINI_MODEL})",
    )
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help=f"Path to SQLite database file (default: {DEFAULT_DB_PATH.name})",
    )
    portal_group = parser.add_mutually_exclusive_group()
    portal_group.add_argument(
        "--submit-portal",
        action="store_true",
        help="Fill https://prize.ird.gov.np/ with extracted bill & payer details, click Generate Prize Coupon, and save the coupon screenshot.",
    )
    portal_group.add_argument(
        "--fill-only",
        action="store_true",
        help="Fill https://prize.ird.gov.np/ and save screenshot WITHOUT clicking Generate Prize Coupon.",
    )
    portal_group.add_argument(
        "--observe-only",
        action="store_true",
        help="Inspect all portal sections with Stagehand .observe() + DOM scanner and fill form WITHOUT clicking Generate Prize Coupon.",
    )
    parser.add_argument(
        "--payment-method",
        choices=["cash", "electronic"],
        default="cash",
        help="How the bill was paid on the IRD portal (default: cash).",
    )
    parser.add_argument(
        "--language",
        choices=["en", "ne"],
        default="en",
        help="Preferred portal UI language (default: en).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run Chromium headless when automating the IRD portal.",
    )
    parser.add_argument(
        "--provider",
        choices=["google", "openrouter"],
        default="google",
        help="Stagehand LLM provider for observe/fallback (default: google).",
    )
    parser.add_argument(
        "--screenshot-dir",
        default=str(DEFAULT_SCREENSHOT_DIR),
        help=f"Directory to save portal screenshots (default: {DEFAULT_SCREENSHOT_DIR.name})",
    )
    parser.add_argument(
        "--log-file",
        default=str(DEFAULT_RUN_LOG_PATH),
        help=f"Path to the IRD portal run log file (default: {DEFAULT_RUN_LOG_PATH.name})",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)

    if args.observe_only and not args.image:
        portal_result = asyncio.run(
            observe_ird_portal_with_stagehand(
                headless=args.headless,
                primary_llm_provider=args.provider,
                screenshot_dir=args.screenshot_dir,
                log_file=args.log_file,
                dom_report_file=DEFAULT_DOM_REPORT_PATH,
            )
        )
        print("\n=== IRD Portal Observe-Only Summary ===")
        print(f"Stage Reached : {portal_result.stage_reached}")
        print(f"DOM Report    : {portal_result.dom_report_file}")
        print(f"Run Log       : {portal_result.log_file}")
        return

    name = args.name or _prompt_required("Enter your name: ")
    mobile = args.mobile or _prompt_required("Enter your mobile number: ")
    address = args.address or _prompt_required("Enter your address: ")
    image_source = args.image or _prompt_required(
        "Enter local bill image path (upload) or paste an image URL: "
    )

    workflow = BillWorkflow(
        db_path=args.db,
        confidence_threshold=args.confidence_threshold,
        model_name=args.model,
    )
    run_kwargs: dict[str, Any] = {}
    if args.submit_portal or args.fill_only:
        run_kwargs = {
            "submit_to_portal": args.submit_portal,
            "fill_only": args.fill_only,
            "payment_method": args.payment_method,
            "language": args.language,
            "headless": args.headless,
            "primary_llm_provider": args.provider,
            "screenshot_dir": args.screenshot_dir,
            "log_file": args.log_file,
        }

    result = workflow.run(
        name=name,
        mobile_number=mobile,
        address=address,
        image_source=image_source,
        **run_kwargs,
    )

    if args.observe_only:
        submission = workflow.build_submission(
            user=result.user,
            bill_details=result.extraction.bill_details,
            payment_method=args.payment_method,
            language=args.language,
        )
        result.portal_result = asyncio.run(
            observe_ird_portal_with_stagehand(
                submission=submission,
                headless=args.headless,
                primary_llm_provider=args.provider,
                screenshot_dir=args.screenshot_dir,
                log_file=args.log_file,
                dom_report_file=DEFAULT_DOM_REPORT_PATH,
            )
        )

    print_workflow_result(result)


if __name__ == "__main__":
    main()
