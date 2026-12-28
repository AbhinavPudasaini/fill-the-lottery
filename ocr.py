from __future__ import annotations

import mimetypes
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, List, Optional, Tuple, Union
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

MAX_IMAGE_BYTES = 20 * 1024 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 30
DEFAULT_OCR_CONFIDENCE_THRESHOLD = 0.75

SUPPORTED_IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}

_FORMAT_TO_MIME = {
    "JPEG": "image/jpeg",
    "JPG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "BMP": "image/bmp",
    "TIFF": "image/tiff",
    "GIF": "image/gif",
}


@dataclass
class OCRResult:
    lines: List[str]
    scores: List[float]
    average_confidence: float
    min_confidence: float

    @property
    def raw_text(self) -> str:
        return "\n".join(self.lines)

    @property
    def has_text(self) -> bool:
        return bool(self.lines)

    def is_confident(self, threshold: float = DEFAULT_OCR_CONFIDENCE_THRESHOLD) -> bool:
        return self.has_text and self.average_confidence >= threshold


def detect_mime_type(image_path: Path, fallback_content_type: Optional[str] = None) -> str:
    """Detect the MIME type of an image from file bytes, extension, or HTTP headers."""
    try:
        from PIL import Image

        with Image.open(image_path) as img:
            if img.format and img.format.upper() in _FORMAT_TO_MIME:
                return _FORMAT_TO_MIME[img.format.upper()]
    except Exception:
        pass

    guessed, _ = mimetypes.guess_type(str(image_path))
    if guessed and guessed.startswith("image/"):
        return guessed

    if fallback_content_type and fallback_content_type.startswith("image/"):
        return fallback_content_type

    return "image/jpeg"


def download_image(image_url: str, destination: Path) -> str:
    """Download an image from an HTTP(S) URL to destination and return its content-type."""
    parsed_url = urlsplit(image_url)
    if (
        parsed_url.scheme.lower() not in {"http", "https"}
        or not parsed_url.hostname
        or parsed_url.username is not None
        or parsed_url.password is not None
    ):
        raise ValueError("Provide a valid HTTP or HTTPS image URL.")

    request = Request(image_url, headers={"User-Agent": "FillTheLotteryOCR/1.0"})
    with urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        content_type = response.headers.get_content_type()
        if (
            not content_type.startswith("image/")
            and content_type != "application/octet-stream"
        ):
            raise ValueError(f"The URL returned {content_type}, not an image.")

        content_length = response.headers.get("Content-Length")
        if content_length is not None and int(content_length) > MAX_IMAGE_BYTES:
            raise ValueError("The image exceeds the 20 MB download limit.")

        downloaded = 0
        with destination.open("wb") as image_file:
            while True:
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                downloaded += len(chunk)
                if downloaded > MAX_IMAGE_BYTES:
                    raise ValueError("The image exceeds the 20 MB download limit.")
                image_file.write(chunk)

    return content_type


@contextmanager
def resolve_image_source(
    image_source: Union[str, Path, bytes],
    filename: Optional[str] = None,
    downloader: Optional[Callable[[str, Path], str]] = None,
) -> Iterator[Tuple[Path, str]]:
    """
    Unified loader that accepts a local image file path (upload), raw image bytes,
    or an HTTP(S) image URL (pasted link), yielding (local_path, mime_type).
    """
    if isinstance(image_source, (bytes, bytearray)):
        if not image_source:
            raise ValueError("Uploaded image bytes cannot be empty.")
        if len(image_source) > MAX_IMAGE_BYTES:
            raise ValueError("The image exceeds the 20 MB size limit.")
        suffix = Path(filename).suffix.lower() if filename else ".img"
        if suffix not in SUPPORTED_IMAGE_SUFFIXES:
            suffix = ".img"
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / ("upload" + suffix)
            image_path.write_bytes(bytes(image_source))
            yield image_path, detect_mime_type(image_path)
        return

    source = str(image_source).strip()
    if len(source) >= 2 and source[0] == source[-1] and source[0] in {'"', "'"}:
        source = source[1:-1].strip()

    if not source:
        raise ValueError("An image file path or image URL is required.")

    if source.lower().startswith(("http://", "https://")):
        parsed_url = urlsplit(source)
        suffix = Path(parsed_url.path).suffix.lower()
        if suffix not in SUPPORTED_IMAGE_SUFFIXES:
            suffix = ".img"
        download_fn = downloader or download_image
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / ("image" + suffix)
            content_type = download_fn(source, image_path)
            yield image_path, detect_mime_type(image_path, content_type)
        return

    if "://" in source:
        raise ValueError("Image URLs must use HTTP or HTTPS.")

    image_path = Path(source).expanduser()
    if not image_path.is_file():
        raise FileNotFoundError(f"Invoice image not found: {image_path}")

    yield image_path, detect_mime_type(image_path)


class BillOCR:
    """Runs PaddleOCR PP-OCRv5 and returns extracted lines along with confidence scores."""

    def __init__(self, ocr_engine: Optional[Any] = None) -> None:
        self._ocr_engine = ocr_engine

    def extract(self, image_path: Union[str, Path]) -> OCRResult:
        if self._ocr_engine is None:
            from paddleocr import PaddleOCR

            self._ocr_engine = PaddleOCR(
                text_detection_model_name="PP-OCRv5_mobile_det",
                text_recognition_model_name="PP-OCRv5_mobile_rec",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                engine="paddle",
            )

        results = self._ocr_engine.predict(input=str(image_path))
        lines: List[str] = []
        scores: List[float] = []

        for result in results:
            result_data = getattr(result, "json", result)
            if callable(result_data):
                result_data = result_data()
            if not isinstance(result_data, dict):
                raise TypeError("PaddleOCR returned an unexpected result format.")

            result_data = result_data.get("res", result_data)
            if not isinstance(result_data, dict):
                raise TypeError("PaddleOCR returned an unexpected result format.")

            recognized_text = result_data.get("rec_texts", [])
            if not isinstance(recognized_text, list):
                raise TypeError("PaddleOCR returned invalid recognized text.")

            recognized_scores = result_data.get("rec_scores", [])
            if recognized_scores is None:
                recognized_scores = []
            if not isinstance(recognized_scores, (list, tuple)):
                try:
                    recognized_scores = list(recognized_scores)
                except TypeError as exc:
                    raise TypeError("PaddleOCR returned invalid confidence scores.") from exc

            for idx, text in enumerate(recognized_text):
                if isinstance(text, str) and text.strip():
                    lines.append(text.strip())
                    if idx < len(recognized_scores) and recognized_scores[idx] is not None:
                        scores.append(float(recognized_scores[idx]))

        if lines and scores:
            avg_conf = sum(scores) / len(scores)
            min_conf = min(scores)
        else:
            avg_conf = 0.0
            min_conf = 0.0

        return OCRResult(
            lines=lines,
            scores=scores,
            average_confidence=avg_conf,
            min_confidence=min_conf,
        )
