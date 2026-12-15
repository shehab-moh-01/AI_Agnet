import json
import logging
import os
import re
import threading
import time
import uuid
from pathlib import Path

from config.settings import PROJECT_DIR


CHATS_DIR = Path(
    os.environ.get("AI_AGENT_CHATS_DIR", PROJECT_DIR / "data" / "chats")
).expanduser().resolve()
_lock = threading.Lock()
_ID_RE = re.compile(r"[a-f0-9]{32}")
_logger = logging.getLogger(__name__)


def _ensure_dir():
    CHATS_DIR.mkdir(parents=True, exist_ok=True)


def _path(chat_id):
    if not isinstance(chat_id, str) or not _ID_RE.fullmatch(chat_id):
        raise ValueError("Invalid chat id")
    root = CHATS_DIR.resolve()
    path = (root / f"{chat_id}.json").resolve()
    if not path.is_relative_to(root):
        raise ValueError("Invalid chat path")
    return path


def _read(chat_id):
    path = _path(chat_id)
    if not path.exists():
        return None
    try:
        chat = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as error:
        raise ValueError(f"Unable to read chat {chat_id}: {error}") from error
    if not isinstance(chat, dict) or chat.get("id") != chat_id:
        raise ValueError(f"Chat {chat_id} has invalid data")
    if (
        not isinstance(chat.get("title"), str)
        or not isinstance(chat.get("messages"), list)
        or not isinstance(chat.get("updated"), (int, float))
        or any(
            not isinstance(message, dict)
            or message.get("role") not in ("user", "assistant")
            or not isinstance(message.get("content"), str)
            for message in chat["messages"]
        )
    ):
        raise ValueError(f"Chat {chat_id} has invalid messages")
    return chat


def _write(chat):
    _ensure_dir()
    path = _path(chat["id"])
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(chat, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def create_chat(title="New chat"):
    if not isinstance(title, str):
        raise ValueError("Title must be a string")
    title = " ".join(title.split())[:80] or "New chat"
    with _lock:
        now = time.time()
        chat = {
            "id": uuid.uuid4().hex,
            "title": title,
            "auto_title": True,
            "created": now,
            "updated": now,
            "messages": [],
        }
        _write(chat)
        return chat


def get_chat(chat_id):
    with _lock:
        return _read(chat_id)


def list_chats():
    with _lock:
        _ensure_dir()
        items = []
        for file in CHATS_DIR.glob("*.json"):
            try:
                chat = _read(file.stem)
                if chat is None:
                    continue
                items.append({
                    "id": chat["id"],
                    "title": chat.get("title", "Untitled"),
                    "updated": chat.get("updated", 0),
                    "count": len(chat.get("messages", [])),
                })
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                _logger.warning("Skipping invalid chat file %s: %s", file, error)
                continue
        items.sort(key=lambda c: c["updated"], reverse=True)
        return items


def append_messages(chat_id, new_messages):
    if not isinstance(new_messages, list) or any(
        not isinstance(message, dict)
        or message.get("role") not in ("user", "assistant")
        or not isinstance(message.get("content"), str)
        for message in new_messages
    ):
        raise ValueError("Messages must be user or assistant text entries")
    with _lock:
        chat = _read(chat_id)
        if chat is None:
            return None
        chat["messages"].extend(new_messages)
        chat["updated"] = time.time()
        if chat.get("auto_title", True) and chat["title"] == "New chat":
            first = next((m["content"] for m in chat["messages"] if m["role"] == "user"), "")
            first = " ".join(first.split())
            if first:
                chat["title"] = first[:48] + ("…" if len(first) > 48 else "")
        _write(chat)
        return chat


def rename_chat(chat_id, title):
    if not isinstance(title, str):
        raise ValueError("Title must be a string")
    title = " ".join(title.split())[:80]
    if not title:
        raise ValueError("Title cannot be empty")
    with _lock:
        chat = _read(chat_id)
        if chat is None:
            return None
        chat["title"] = title
        chat["auto_title"] = False
        chat["updated"] = time.time()
        _write(chat)
        return chat


def delete_chat(chat_id):
    with _lock:
        path = _path(chat_id)
        if path.exists():
            path.unlink()
            return True
        return False