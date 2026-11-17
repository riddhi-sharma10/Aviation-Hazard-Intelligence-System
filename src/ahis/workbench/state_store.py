"""What the user keeps: saved cases (an analysis, a chat, a plan, a series view) with notes, and chat sessions.

One small SQLite file under `data/workbench/`, separate from the rebuilt report store so a rebuild never touches a user's work.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

KINDS = ("analysis", "chat", "plan", "series", "upload", "note")


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class StateStore:
    def __init__(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._con = sqlite3.connect(path, check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        with self._lock, self._con:
            self._con.execute("CREATE TABLE IF NOT EXISTS cases (id TEXT PRIMARY KEY, kind TEXT, title TEXT, created TEXT, updated TEXT, notes TEXT, payload TEXT)")
            self._con.execute("CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, title TEXT, created TEXT, updated TEXT, messages TEXT, context TEXT)")

    def close(self) -> None:
        with self._lock:
            self._con.close()

    # ---- cases ------------------------------------------------------------------------------------------------------
    @staticmethod
    def _case(r: sqlite3.Row, with_payload: bool = True) -> dict:
        d = {"id": r["id"], "kind": r["kind"], "title": r["title"], "created": r["created"], "updated": r["updated"], "notes": r["notes"] or ""}
        if with_payload:
            d["payload"] = json.loads(r["payload"] or "{}")
        return d

    def create_case(self, kind: str, title: str, payload: dict, notes: str = "") -> dict:
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        title = (title or "").strip() or "Untitled"
        cid, now = uuid.uuid4().hex[:10], _now()
        with self._lock, self._con:
            self._con.execute("INSERT INTO cases VALUES (?,?,?,?,?,?,?)", (cid, kind, title[:140], now, now, notes, json.dumps(payload)))
        return self.get_case(cid)

    def get_case(self, cid: str) -> dict:
        with self._lock:
            r = self._con.execute("SELECT * FROM cases WHERE id = ?", (cid,)).fetchone()
        if r is None:
            raise KeyError(cid)
        return self._case(r)

    def list_cases(self, kind: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM cases", ()
        if kind:
            q, args = q + " WHERE kind = ?", (kind,)
        with self._lock:
            rows = self._con.execute(q + " ORDER BY updated DESC", args).fetchall()
        return [self._case(r, with_payload=False) for r in rows]

    def update_case(self, cid: str, title: str | None = None, notes: str | None = None) -> dict:
        self.get_case(cid)
        with self._lock, self._con:
            if title is not None:
                self._con.execute("UPDATE cases SET title = ? WHERE id = ?", ((title.strip() or "Untitled")[:140], cid))
            if notes is not None:
                self._con.execute("UPDATE cases SET notes = ? WHERE id = ?", (notes, cid))
            self._con.execute("UPDATE cases SET updated = ? WHERE id = ?", (_now(), cid))
        return self.get_case(cid)

    def delete_case(self, cid: str) -> None:
        self.get_case(cid)
        with self._lock, self._con:
            self._con.execute("DELETE FROM cases WHERE id = ?", (cid,))

    # ---- chats ------------------------------------------------------------------------------------------------------
    def create_chat(self, title: str = "New conversation") -> dict:
        cid, now = uuid.uuid4().hex[:10], _now()
        with self._lock, self._con:
            self._con.execute("INSERT INTO chats VALUES (?,?,?,?,?,?)", (cid, title, now, now, "[]", "{}"))
        return self.get_chat(cid)

    def get_chat(self, cid: str) -> dict:
        with self._lock:
            r = self._con.execute("SELECT * FROM chats WHERE id = ?", (cid,)).fetchone()
        if r is None:
            raise KeyError(cid)
        return {"id": r["id"], "title": r["title"], "created": r["created"], "updated": r["updated"],
                "messages": json.loads(r["messages"]), "context": json.loads(r["context"])}

    def list_chats(self) -> list[dict]:
        with self._lock:
            rows = self._con.execute("SELECT id, title, created, updated, messages FROM chats ORDER BY updated DESC").fetchall()
        return [{"id": r["id"], "title": r["title"], "created": r["created"], "updated": r["updated"], "n_messages": len(json.loads(r["messages"]))} for r in rows]

    def append_chat(self, cid: str, messages: list[dict], context: dict, title: str | None = None) -> dict:
        chat = self.get_chat(cid)
        chat["messages"] += messages
        new_title = title if title and chat["title"] == "New conversation" else chat["title"]
        with self._lock, self._con:
            self._con.execute("UPDATE chats SET messages = ?, context = ?, title = ?, updated = ? WHERE id = ?",
                              (json.dumps(chat["messages"]), json.dumps(context), new_title, _now(), cid))
        return self.get_chat(cid)

    def delete_chat(self, cid: str) -> None:
        self.get_chat(cid)
        with self._lock, self._con:
            self._con.execute("DELETE FROM chats WHERE id = ?", (cid,))
