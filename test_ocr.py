import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from main import InvoiceProcessor


class FakeOCRResult:
    json = {
        "res": {
            "rec_texts": ["  Invoice #42  ", "", "Total: $18.50", None],
        }
    }


class FakeOCREngine:
    def __init__(self) -> None:
        self.last_input = ""

    def predict(self, input: str) -> list:
        self.last_input = input
        return [FakeOCRResult()]


class InvoiceProcessorTests(unittest.TestCase):
    def test_extracts_text_and_writes_it_to_a_text_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "invoice.png"
            output_path = Path(directory) / "details.txt"
            image_path.write_bytes(b"test image")
            ocr_engine = FakeOCREngine()

            details = InvoiceProcessor(ocr_engine).process_image(
                image_path, output_path
            )

            self.assertEqual(details, ["Invoice #42", "Total: $18.50"])
            self.assertEqual(ocr_engine.last_input, str(image_path))
            self.assertEqual(
                output_path.read_text(encoding="utf-8"),
                "Invoice #42\nTotal: $18.50\n",
            )

    def test_downloads_image_url_before_running_ocr(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "details.txt"

            with patch.object(InvoiceProcessor, "_download_image") as download_image:
                details = InvoiceProcessor(FakeOCREngine()).process_image(
                    "https://example.com/invoice.png", output_path
                )

            download_image.assert_called_once()
            self.assertEqual(details, ["Invoice #42", "Total: $18.50"])
            self.assertTrue(output_path.is_file())

    def test_rejects_non_http_image_urls(self) -> None:
        processor = InvoiceProcessor(FakeOCREngine())

        with self.assertRaisesRegex(ValueError, "HTTP or HTTPS"):
            processor.process_image("ftp://example.com/invoice.png")


if __name__ == "__main__":
    unittest.main()
