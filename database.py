from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Union

DEFAULT_DB_PATH = Path(__file__).with_name("lottery.db")


@dataclass
class UserRecord:
    id: Optional[int]
    name: str
    mobile_number: str
    address: str
    created_at: Optional[str] = None


class UserDatabase:
    """Simple SQLite persistence layer for user contact details."""

    def __init__(self, db_path: Union[str, Path] = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    mobile_number TEXT NOT NULL,
                    address TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                )
                """
            )
            conn.commit()

    def save_user(
        self,
        name: str,
        mobile_number: str,
        address: str,
        user_id: Optional[int] = None,
    ) -> UserRecord:
        cleaned_name = name.strip()
        cleaned_mobile = mobile_number.strip()
        cleaned_address = address.strip()

        if not cleaned_name:
            raise ValueError("Name is required.")
        if not cleaned_mobile:
            raise ValueError("Mobile number is required.")
        if not cleaned_address:
            raise ValueError("Address is required.")

        saved_id: Optional[int] = None
        with self._connect() as conn:
            if user_id is not None:
                cursor = conn.execute(
                    """
                    UPDATE users
                    SET name = ?, mobile_number = ?, address = ?
                    WHERE id = ?
                    """,
                    (cleaned_name, cleaned_mobile, cleaned_address, user_id),
                )
                if cursor.rowcount > 0:
                    conn.commit()
                    saved_id = user_id

            if saved_id is None:
                cursor = conn.execute(
                    """
                    INSERT INTO users (name, mobile_number, address)
                    VALUES (?, ?, ?)
                    """,
                    (cleaned_name, cleaned_mobile, cleaned_address),
                )
                conn.commit()
                saved_id = int(cursor.lastrowid)

        saved = self.get_user(saved_id)
        if saved is None:
            raise RuntimeError("Failed to retrieve saved user record.")
        return saved

    def get_user(self, user_id: int) -> Optional[UserRecord]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, name, mobile_number, address, created_at
                FROM users
                WHERE id = ?
                """,
                (user_id,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def find_by_mobile(self, mobile_number: str) -> Optional[UserRecord]:
        cleaned_mobile = mobile_number.strip()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, name, mobile_number, address, created_at
                FROM users
                WHERE mobile_number = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (cleaned_mobile,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_users(self) -> List[UserRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, name, mobile_number, address, created_at
                FROM users
                ORDER BY id ASC
                """
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> UserRecord:
        return UserRecord(
            id=int(row["id"]),
            name=str(row["name"]),
            mobile_number=str(row["mobile_number"]),
            address=str(row["address"]),
            created_at=str(row["created_at"]) if row["created_at"] is not None else None,
        )
