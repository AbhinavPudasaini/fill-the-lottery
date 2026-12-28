from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from typing import Any, List
from unittest.mock import patch

from langchain_core.messages import HumanMessage, SystemMessage

from database import UserDatabase
from extractor import CUSTOMER_BILL_SYSTEM_PROMPT, BillDetails, GeminiBillExtractor
from main import User, main
from ocr import BillOCR
from workflow import BillWorkflow


class FakeOCRResult:
    def __init__(self, texts: List[Any], scores: List[Any]) -> None:
        self.json = {
            "res": {
                "rec_texts": texts,
                "rec_scores": scores,
            }
        }


class FakeOCREngine:
    def __init__(self, texts: List[Any], scores: List[Any]) -> None:
        self._texts = texts
        self._scores = scores
        self.last_input = ""

    def predict(self, input: str) -> list:
        self.last_input = input
        return [FakeOCRResult(self._texts, self._scores)]


class FakeStructuredLLM:
    def __init__(self, response: BillDetails) -> None:
        self.response = response
        self.calls: List[list[Any]] = []

    def invoke(self, messages: list[Any]) -> BillDetails:
        self.calls.append(messages)
        return self.response


def _sample_png_bytes() -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (20, 20), color=(255, 255, 255)).save(buffer, format="PNG")
    return buffer.getvalue()


class UserDatabaseTests(unittest.TestCase):
    def test_saves_updates_and_queries_user_in_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "test_lottery.db"
            db = UserDatabase(db_path)

            saved = db.save_user("Aarav Karki", "9841000001", "Lalitpur, Nepal")
            self.assertIsNotNone(saved.id)
            self.assertEqual(saved.name, "Aarav Karki")
            self.assertEqual(saved.mobile_number, "9841000001")
            self.assertEqual(saved.address, "Lalitpur, Nepal")

            fetched = db.get_user(saved.id)
            self.assertIsNotNone(fetched)
            self.assertEqual(fetched.name, "Aarav Karki")

            by_mobile = db.find_by_mobile("9841000001")
            self.assertIsNotNone(by_mobile)
            self.assertEqual(by_mobile.id, saved.id)

            updated = db.save_user(
                "Aarav Karki", "9841000001", "Kathmandu, Nepal", user_id=saved.id
            )
            self.assertEqual(updated.id, saved.id)
            self.assertEqual(updated.address, "Kathmandu, Nepal")
            self.assertEqual(len(db.list_users()), 1)

    def test_main_user_class_persists_to_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "users.db"
            user = User("Sita Thapa", "9812345678", "Pokhara")
            user_id = user.save_personal_details(db_path=db_path)

            self.assertEqual(user_id, 1)
            db = UserDatabase(db_path)
            record = db.get_user(user_id)
            self.assertIsNotNone(record)
            self.assertEqual(record.name, "Sita Thapa")
            self.assertEqual(record.mobile_number, "9812345678")
            self.assertEqual(record.address, "Pokhara")


class BillWorkflowTests(unittest.TestCase):
    def test_high_confidence_ocr_routes_text_to_gemini_llm(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "lottery.db"
            image_path = Path(directory) / "bill.png"
            image_path.write_bytes(_sample_png_bytes())

            ocr_engine = FakeOCREngine(
                texts=[
                    "ABC SUPERMARKET",
                    "PAN No: 601234567",
                    "Bill No: INV-2082-0045",
                    "Date: 2026-12-07",
                    "Grand Total: 1450.75",
                ],
                scores=[0.96, 0.94, 0.91, 0.95, 0.93],
            )
            expected = BillDetails(
                pan_number="601234567",
                bill_date="2026-12-07",
                bill_number="INV-2082-0045",
                total_amount=1450.75,
            )
            fake_llm = FakeStructuredLLM(expected)

            workflow = BillWorkflow(
                db=UserDatabase(db_path),
                ocr=BillOCR(ocr_engine=ocr_engine),
                extractor=GeminiBillExtractor(structured_llm=fake_llm),
                confidence_threshold=0.75,
            )

            result = workflow.run(
                name="Ramesh Adhikari",
                mobile_number="9851000002",
                address="Kathmandu",
                image_source=image_path,
            )

            self.assertEqual(result.user.id, 1)
            self.assertEqual(result.extraction.extraction_method, "ocr_then_llm")
            self.assertGreaterEqual(result.extraction.ocr_result.average_confidence, 0.90)
            self.assertEqual(result.extraction.bill_details, expected)

            self.assertEqual(len(fake_llm.calls), 1)
            system_msg, human_msg = fake_llm.calls[0]
            self.assertIsInstance(system_msg, SystemMessage)
            self.assertEqual(system_msg.content, CUSTOMER_BILL_SYSTEM_PROMPT)
            self.assertIsInstance(human_msg, HumanMessage)
            self.assertIsInstance(human_msg.content, str)
            self.assertIn("PAN No: 601234567", human_msg.content)

    def test_low_confidence_ocr_falls_back_to_gemini_vision_with_image(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "lottery.db"
            image_path = Path(directory) / "blurry_bill.png"
            image_path.write_bytes(_sample_png_bytes())

            ocr_engine = FakeOCREngine(
                texts=["P4N N0: 60I23???", "T0tal: ???"],
                scores=[0.42, 0.38],
            )
            expected = BillDetails(
                pan_number="601234567",
                bill_date="2026-12-05",
                bill_number="B-991",
                total_amount=820.0,
            )
            fake_llm = FakeStructuredLLM(expected)

            workflow = BillWorkflow(
                db=UserDatabase(db_path),
                ocr=BillOCR(ocr_engine=ocr_engine),
                extractor=GeminiBillExtractor(structured_llm=fake_llm),
                confidence_threshold=0.75,
            )

            result = workflow.run(
                name="Nisha Gurung",
                mobile_number="9801112233",
                address="Bhaktapur",
                image_source=image_path,
            )

            self.assertEqual(result.extraction.extraction_method, "vision_llm")
            self.assertLess(result.extraction.ocr_result.average_confidence, 0.75)
            self.assertEqual(result.extraction.bill_details, expected)

            self.assertEqual(len(fake_llm.calls), 1)
            system_msg, human_msg = fake_llm.calls[0]
            self.assertIsInstance(system_msg, SystemMessage)
            self.assertIsInstance(human_msg, HumanMessage)
            self.assertIsInstance(human_msg.content, list)
            image_parts = [
                part
                for part in human_msg.content
                if isinstance(part, dict) and part.get("type") == "image_url"
            ]
            self.assertEqual(len(image_parts), 1)
            self.assertTrue(
                image_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
            )

    def test_empty_ocr_falls_back_to_gemini_vision(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "lottery.db"
            ocr_engine = FakeOCREngine(texts=[], scores=[])
            expected = BillDetails(
                pan_number="304556789",
                bill_date="2026-12-01",
                bill_number="0012",
                total_amount=500.0,
            )
            fake_llm = FakeStructuredLLM(expected)

            workflow = BillWorkflow(
                db=UserDatabase(db_path),
                ocr=BillOCR(ocr_engine=ocr_engine),
                extractor=GeminiBillExtractor(structured_llm=fake_llm),
            )

            outcome = workflow.process_bill_image(
                image_source=_sample_png_bytes(),
                filename="uploaded_receipt.png",
            )

            self.assertEqual(outcome.extraction_method, "vision_llm")
            self.assertEqual(outcome.ocr_result.average_confidence, 0.0)
            self.assertEqual(outcome.bill_details, expected)

    def test_url_image_source_downloads_and_processes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "lottery.db"
            png_bytes = _sample_png_bytes()

            def fake_download(_url: str, destination: Path) -> str:
                destination.write_bytes(png_bytes)
                return "image/png"

            ocr_engine = FakeOCREngine(
                texts=["PAN: 609999999", "Total: 250.00"],
                scores=[0.92, 0.89],
            )
            expected = BillDetails(
                pan_number="609999999",
                bill_date="2026-12-06",
                bill_number="101",
                total_amount=250.0,
            )
            fake_llm = FakeStructuredLLM(expected)

            workflow = BillWorkflow(
                db=UserDatabase(db_path),
                ocr=BillOCR(ocr_engine=ocr_engine),
                extractor=GeminiBillExtractor(structured_llm=fake_llm),
            )

            with patch("ocr.download_image", side_effect=fake_download) as mock_dl:
                outcome = workflow.process_bill_image("https://example.com/bill.png")

            mock_dl.assert_called_once()
            self.assertEqual(outcome.extraction_method, "ocr_then_llm")
            self.assertEqual(outcome.bill_details, expected)

    def test_cli_prints_extracted_details_and_saves_user(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "cli.db"
            image_path = Path(directory) / "bill.png"
            image_path.write_bytes(_sample_png_bytes())

            expected = BillDetails(
                pan_number="601122334",
                bill_date="2026-12-08",
                bill_number="INV-77",
                total_amount=3199.5,
            )
            fake_llm = FakeStructuredLLM(expected)
            ocr_engine = FakeOCREngine(
                texts=["PAN 601122334", "INV-77", "3199.50"],
                scores=[0.95, 0.90, 0.92],
            )

            def fake_workflow_factory(
                db_path: str,
                confidence_threshold: float,
                model_name: str | None,
            ) -> BillWorkflow:
                return BillWorkflow(
                    db=UserDatabase(db_path),
                    ocr=BillOCR(ocr_engine=ocr_engine),
                    extractor=GeminiBillExtractor(structured_llm=fake_llm),
                    confidence_threshold=confidence_threshold,
                )

            stdout_capture = io.StringIO()
            with (
                patch("main.BillWorkflow", side_effect=fake_workflow_factory),
                patch("sys.stdout", stdout_capture),
            ):
                main(
                    [
                        "--name",
                        "Bikash Rai",
                        "--mobile",
                        "9849000011",
                        "--address",
                        "Biratnagar",
                        "--image",
                        str(image_path),
                        "--db",
                        str(db_path),
                    ]
                )

            output = stdout_capture.getvalue()
            self.assertIn("Bikash Rai", output)
            self.assertIn("601122334", output)
            self.assertIn("2026-12-08", output)
            self.assertIn("INV-77", output)
            self.assertIn("3199.5", output)

            saved_users = UserDatabase(db_path).list_users()
            self.assertEqual(len(saved_users), 1)
            self.assertEqual(saved_users[0].mobile_number, "9849000011")


if __name__ == "__main__":
    unittest.main()
