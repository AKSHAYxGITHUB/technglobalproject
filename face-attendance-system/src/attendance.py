"""SQLite-backed attendance log.

Schema:
  students(name, enrolled_on)          - everyone known to the system,
                                         registered when enrollment runs
  attendance(name, date, time, confidence) - one row per person per day,
                                         enforced by a UNIQUE constraint

The one-mark-per-day rule lives in the database rather than application
code so no code path (still image, live camera, future API) can create
duplicates.

CLI helpers:
  python -m src.attendance --today
  python -m src.attendance --export attendance.csv
"""

import argparse
import csv
import sqlite3
from datetime import datetime
from pathlib import Path

from .face_engine import PROJECT_ROOT

DB_FILE = PROJECT_ROOT / "data" / "attendance.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    enrolled_on TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attendance (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL,
    date       TEXT NOT NULL,
    time       TEXT NOT NULL,
    confidence REAL,
    UNIQUE (name, date)
);
"""


class AttendanceLog:
    """Marks and queries attendance records."""

    def __init__(self, db_path=DB_FILE):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def register_student(self, name):
        """Add a student to the roster if not already present.

        Called by enroll.py for every enrolled identity, so enrolled_on
        genuinely records the enrollment date.
        """
        self.conn.execute(
            "INSERT OR IGNORE INTO students (name, enrolled_on) VALUES (?, ?)",
            (name, datetime.now().strftime("%Y-%m-%d")),
        )
        self.conn.commit()

    def mark(self, name, confidence=None):
        """Mark someone present today. Returns True only for a new mark."""
        now = datetime.now()
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO attendance (name, date, time, confidence) "
            "VALUES (?, ?, ?, ?)",
            (name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), confidence),
        )
        self.conn.commit()
        # Safety net: if the classifier knows someone the roster does not
        # (say, the DB was deleted after enrollment), keep them visible in
        # the dashboard rather than silently dropping their marks.
        self.register_student(name)
        return cur.rowcount == 1

    def today(self):
        return self.records(date=datetime.now().strftime("%Y-%m-%d"))

    def records(self, date=None, start=None, end=None):
        """Attendance rows, optionally for one date or a date range."""
        query = ("SELECT name, date, time, confidence FROM attendance "
                 "WHERE 1=1")
        params = []
        if date:
            query += " AND date = ?"
            params.append(date)
        if start:
            query += " AND date >= ?"
            params.append(start)
        if end:
            query += " AND date <= ?"
            params.append(end)
        query += " ORDER BY date DESC, time"
        return self.conn.execute(query, params).fetchall()

    def students(self):
        rows = self.conn.execute("SELECT name FROM students ORDER BY name")
        return [r[0] for r in rows.fetchall()]

    def export_csv(self, path):
        rows = self.records()
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "date", "time", "confidence"])
            writer.writerows(rows)
        return len(rows)

    def close(self):
        self.conn.close()


def main():
    parser = argparse.ArgumentParser(description="Query the attendance log")
    parser.add_argument("--today", action="store_true",
                        help="print today's attendance")
    parser.add_argument("--export", metavar="PATH",
                        help="export all records to a CSV file")
    args = parser.parse_args()

    log = AttendanceLog()
    if args.export:
        count = log.export_csv(args.export)
        print(f"Exported {count} records to {args.export}")
    else:
        rows = log.today() if args.today else log.records()
        if not rows:
            print("No attendance records found.")
        for name, date, time_, conf in rows:
            conf_str = f"{conf:.2f}" if conf is not None else "-"
            print(f"{date}  {time_}  {name:<25} confidence={conf_str}")
    log.close()


if __name__ == "__main__":
    main()
