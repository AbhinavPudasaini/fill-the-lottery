from __future__ import annotations

import traceback
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Union

DEFAULT_RUN_LOG_PATH = Path(__file__).with_name("lottery_run_log.txt")
DEFAULT_LOG_DIR = Path(__file__).with_name("logs")


class RunLogger:
    """Crash-safe incremental text logger modeled after the reference project's RunLogger.

    Writes every step, observed DOM section, form-fill action, and traceback to both:
      1. The latest run log file (`lottery_run_log.txt` by default, overwritten per run)
      2. An optional timestamped archival log inside `logs/` so historical runs are preserved.
    """

    def __init__(
        self,
        log_path: Union[str, Path] = DEFAULT_RUN_LOG_PATH,
        *,
        archive_dir: Optional[Union[str, Path]] = DEFAULT_LOG_DIR,
        run_prefix: str = "lottery_run",
        secrets: Optional[Iterable[str]] = None,
        console: bool = True,
    ) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("", encoding="utf-8")

        self.archive_path: Optional[Path] = None
        if archive_dir is not None:
            archive_root = Path(archive_dir)
            archive_root.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.archive_path = archive_root / f"{run_prefix}_{stamp}.txt"
            self.archive_path.write_text("", encoding="utf-8")

        self._secrets = [s for s in (secrets or []) if s]
        self._console = console

    def _sanitize(self, text: str) -> str:
        clean = text
        for secret in self._secrets:
            if secret and secret in clean:
                clean = clean.replace(secret, "<REDACTED>")
        return clean

    def _write_raw(self, text: str, *, also_print: Optional[bool] = None) -> None:
        safe = self._sanitize(text)
        payload = safe if safe.endswith("\n") else safe + "\n"
        for target in (self.log_path, self.archive_path):
            if target is None:
                continue
            with target.open("a", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
        should_print = self._console if also_print is None else also_print
        if should_print:
            print(safe, flush=True)

    def header(self, title: str, metadata: dict[str, str]) -> None:
        lines = [
            "=" * 78,
            title,
            "=" * 78,
        ]
        for key, value in metadata.items():
            lines.append(f"{key:<24}: {value}")
        lines.append("=" * 78)
        self._write_raw("\n".join(lines))

    def step(self, step_tag: str, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self._write_raw(f"[{ts}] [{step_tag}] {message}")

    def section(self, title: str, body: Union[str, list[str]]) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        content = "\n".join(body) if isinstance(body, list) else body
        block = f"\n--- [{ts}] {title} ---\n{content}\n"
        self._write_raw(block)

    def error(self, step_tag: str, exc: BaseException) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        tb = traceback.format_exc().strip()
        block = (
            f"\n!!! [{ts}] [ERROR in {step_tag}] {type(exc).__name__}: {exc}\n"
            f"{tb}\n"
        )
        self._write_raw(block)

    def footer(self, summary: dict[str, str]) -> None:
        lines = [
            "\n" + "=" * 78,
            "RUN SUMMARY",
            "=" * 78,
        ]
        for key, value in summary.items():
            lines.append(f"{key:<24}: {value}")
        lines.append("=" * 78)
        self._write_raw("\n".join(lines))
