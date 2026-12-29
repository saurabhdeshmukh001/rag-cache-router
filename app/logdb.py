import sqlite3
import time

COLUMNS = ["ts", "run", "query", "route", "model", "cache_hit", "escalated",
           "input_tokens", "output_tokens", "cost", "latency_ms", "quality", "error"]


class Log:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute(f"CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY, {', '.join(COLUMNS)})")

    def add(self, **row) -> int:
        row["ts"] = time.time()
        cur = self.db.execute(
            f"INSERT INTO requests ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
            [row.get(c) for c in COLUMNS])
        self.db.commit()
        return cur.lastrowid

    def set_quality(self, row_id: int, quality: float):
        self.db.execute("UPDATE requests SET quality=? WHERE id=?", (quality, row_id))
        self.db.commit()
