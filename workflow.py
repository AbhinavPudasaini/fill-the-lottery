from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Union

from database import DEFAULT_DB_PATH, UserDatabase, UserRecord
from extractor import BillDetails, GeminiBillExtractor
from ird_dom_scanner import LanguageCode, PaymentMethod
from ird_lottery_agent import (
    DEFAULT_SCREENSHOT_DIR,
    LotteryRunResult,
    LotterySubmission,
    submit_ird_lottery_bill,
)
from ocr import (
    DEFAULT_OCR_CONFIDENCE_THRESHOLD,
    BillOCR,
    OCRResult,
    resolve_image_source,
)
from run_logger import DEFAULT_RUN_LOG_PATH
from stagehand_config import LLMProvider

ExtractionMethod = Literal["ocr_then_llm", "vision_llm"]


@dataclass
class BillExtractionOutcome:
    ocr_result: OCRResult
    extraction_method: ExtractionMethod
    confidence_threshold: float
    bill_details: BillDetails


@dataclass
class WorkflowResult:
    user: UserRecord
    extraction: BillExtractionOutcome
    portal_result: Optional[LotteryRunResult] = None


class BillWorkflow:
    """
    End-to-end bill extraction workflow:
      1. Save user's name, mobile number, and address to SQLite.
      2. Accept a local bill image (upload) or HTTP(S) image link.
      3. Run PaddleOCR first and inspect OCR confidence.
      4. If OCR confidence is high -> send OCR text to Gemini LLM (structured output).
         If OCR confidence is low or empty -> send image directly to Gemini Vision LLM (structured output).
    """

    def __init__(
        self,
        db: Optional[UserDatabase] = None,
        ocr: Optional[BillOCR] = None,
        extractor: Optional[GeminiBillExtractor] = None,
        confidence_threshold: float = DEFAULT_OCR_CONFIDENCE_THRESHOLD,
        db_path: Union[str, Path] = DEFAULT_DB_PATH,
        model_name: Optional[str] = None,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0.")
        self.db = db if db is not None else UserDatabase(db_path=db_path)
        self.ocr = ocr if ocr is not None else BillOCR()
        self.extractor = (
            extractor
            if extractor is not None
            else GeminiBillExtractor(model_name=model_name)
        )
        self.confidence_threshold = confidence_threshold

    def register_user(
        self,
        name: str,
        mobile_number: str,
        address: str,
    ) -> UserRecord:
        return self.db.save_user(
            name=name,
            mobile_number=mobile_number,
            address=address,
        )

    def process_bill_image(
        self,
        image_source: Union[str, Path, bytes],
        filename: Optional[str] = None,
    ) -> BillExtractionOutcome:
        with resolve_image_source(image_source, filename=filename) as (
            image_path,
            mime_type,
        ):
            ocr_result = self.ocr.extract(image_path)

            if ocr_result.is_confident(self.confidence_threshold):
                extraction_method: ExtractionMethod = "ocr_then_llm"
                bill_details = self.extractor.extract_from_text(ocr_result.raw_text)
            else:
                extraction_method = "vision_llm"
                bill_details = self.extractor.extract_from_image(
                    image_path,
                    mime_type=mime_type,
                )

        return BillExtractionOutcome(
            ocr_result=ocr_result,
            extraction_method=extraction_method,
            confidence_threshold=self.confidence_threshold,
            bill_details=bill_details,
        )

    @staticmethod
    def build_submission(
        user: UserRecord,
        bill_details: BillDetails,
        *,
        payment_method: PaymentMethod = "cash",
        language: LanguageCode = "en",
    ) -> LotterySubmission:
        return LotterySubmission(
            bill_number=bill_details.bill_number or "",
            seller_pan_no=bill_details.pan_number or "",
            bill_date=bill_details.bill_date or "",
            billed_total_amount=(
                "" if bill_details.total_amount is None else bill_details.total_amount
            ),
            payer_name=user.name,
            mobile_number=user.mobile_number,
            address=user.address,
            payment_method=payment_method,
            language=language,
        )

    def run(
        self,
        name: str,
        mobile_number: str,
        address: str,
        image_source: Union[str, Path, bytes],
        filename: Optional[str] = None,
        *,
        submit_to_portal: bool = False,
        fill_only: bool = False,
        payment_method: PaymentMethod = "cash",
        language: LanguageCode = "en",
        headless: bool = False,
        primary_llm_provider: LLMProvider = "google",
        screenshot_dir: Union[str, Path] = DEFAULT_SCREENSHOT_DIR,
        log_file: Union[str, Path] = DEFAULT_RUN_LOG_PATH,
    ) -> WorkflowResult:
        user = self.register_user(
            name=name,
            mobile_number=mobile_number,
            address=address,
        )
        extraction = self.process_bill_image(
            image_source=image_source,
            filename=filename,
        )
        portal_result: Optional[LotteryRunResult] = None
        if submit_to_portal or fill_only:
            submission = self.build_submission(
                user=user,
                bill_details=extraction.bill_details,
                payment_method=payment_method,
                language=language,
            )
            portal_result = asyncio.run(
                submit_ird_lottery_bill(
                    submission=submission,
                    submit=not fill_only,
                    headless=headless,
                    primary_llm_provider=primary_llm_provider,
                    screenshot_dir=screenshot_dir,
                    log_file=log_file,
                )
            )
        return WorkflowResult(
            user=user,
            extraction=extraction,
            portal_result=portal_result,
        )
