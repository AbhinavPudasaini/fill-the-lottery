from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any, Optional, Union

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from ocr import detect_mime_type

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

CUSTOMER_BILL_SYSTEM_PROMPT = (
    "You are an expert assistant extracting details from a bill, invoice, or receipt "
    "that a customer receives after making a purchase.\n"
    "Extract the following fields accurately:\n"
    "1. pan_number: The PAN (Permanent Account Number / VAT-PAN number) printed on the bill. "
    "Do not confuse it with phone numbers, invoice numbers, or company registration numbers. "
    "If there is a seller/merchant PAN printed on the bill and the buyer PAN is blank, extract the merchant PAN.\n"
    "2. bill_date: The date the bill was issued, preserved accurately as printed on the bill.\n"
    "3. bill_number: The bill number, invoice number, or receipt number printed on the bill.\n"
    "4. total_amount: The final grand total / net payable amount of the bill as a number "
    "(after discounts and taxes/VAT, not a subtotal).\n"
    "If any field is genuinely missing or unreadable, return null for that field rather than guessing."
)


class BillDetails(BaseModel):
    """Structured details extracted from a customer's bill."""

    pan_number: Optional[str] = Field(
        default=None,
        description=(
            "PAN (Permanent Account Number / VAT-PAN) printed on the customer's bill. "
            "Null if not found."
        ),
    )
    bill_date: Optional[str] = Field(
        default=None,
        description="Date of the bill as printed on the customer's bill. Null if not found.",
    )
    bill_number: Optional[str] = Field(
        default=None,
        description="Bill number, invoice number, or receipt number on the customer's bill. Null if not found.",
    )
    total_amount: Optional[float] = Field(
        default=None,
        description=(
            "Final grand total / net payable amount of the customer's bill as a number "
            "(without currency symbols). Null if not found."
        ),
    )


class GeminiBillExtractor:
    """Extracts structured BillDetails using a Gemini vision model via LangChain."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        structured_llm: Optional[Any] = None,
    ) -> None:
        load_dotenv()
        self.model_name = model_name or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self._api_key = api_key
        self._structured_llm = structured_llm

    def _get_structured_llm(self) -> Any:
        if self._structured_llm is not None:
            return self._structured_llm

        resolved_key = (
            self._api_key
            or os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )
        if not resolved_key:
            raise ValueError(
                "Gemini API key not found. Set GOOGLE_API_KEY or GEMINI_API_KEY "
                "in your environment or in a .env file."
            )

        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=self.model_name,
            temperature=0,
            api_key=resolved_key,
        )
        self._structured_llm = llm.with_structured_output(BillDetails)
        return self._structured_llm

    def extract_from_text(self, ocr_text: str) -> BillDetails:
        """Extract BillDetails from OCR text using the Gemini LLM."""
        cleaned_text = ocr_text.strip()
        if not cleaned_text:
            raise ValueError("OCR text is empty; cannot extract bill details from text.")

        messages = [
            SystemMessage(content=CUSTOMER_BILL_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    "Extract the PAN number, bill date, bill number, and total amount "
                    "from the following OCR text of a customer's bill:\n\n"
                    f"{cleaned_text}"
                )
            ),
        ]
        return self._invoke_structured(messages)

    def extract_from_image(
        self,
        image_path: Union[str, Path],
        mime_type: Optional[str] = None,
    ) -> BillDetails:
        """Extract BillDetails directly from a bill image using the Gemini vision model."""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Bill image not found: {path}")

        resolved_mime = mime_type or detect_mime_type(path)
        image_b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
        data_uri = f"data:{resolved_mime};base64,{image_b64}"

        messages = [
            SystemMessage(content=CUSTOMER_BILL_SYSTEM_PROMPT),
            HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": (
                            "Inspect this image of a customer's bill and extract the "
                            "PAN number, bill date, bill number, and total amount."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": data_uri},
                    },
                ]
            ),
        ]
        return self._invoke_structured(messages)

    def _invoke_structured(self, messages: list[Any]) -> BillDetails:
        result = self._get_structured_llm().invoke(messages)
        if isinstance(result, BillDetails):
            return result
        if isinstance(result, dict):
            return BillDetails.model_validate(result)
        raise TypeError(f"Unexpected structured output type: {type(result).__name__}")
