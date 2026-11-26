"""Short-lived, server-side state for the optional AI features.

The browser's signed (not encrypted) session cookie only carries a random state id. Everything
else - a pending symptom review, the chat history, cached explanations - stays in this process's
memory, expires after a period of inactivity and is never written to disk. With several worker
processes each process has its own store; Waitress (the bundled server) uses one process.
"""
from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AIState:
    sid: str
    created: float
    expires: float
    requests: int = 0
    review: dict[str, Any] | None = None  # pending symptom review (see ai_symptom_service)
    no_match: dict[str, Any] | None = None  # context for the "no recognized symptoms" page
    result_key: str | None = None  # fingerprint of the result the chat belongs to
    chat: list[dict[str, str]] = field(default_factory=list)
    chat_turns: int = 0
    cache: dict[str, Any] = field(default_factory=dict)
    in_flight: set[str] = field(default_factory=set)
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def reset_result(self, result_key: str | None) -> None:
        """Forget everything tied to the previous result (chat history, cached answers)."""
        with self.lock:
            self.result_key = result_key
            self.chat.clear()
            self.chat_turns = 0
            self.cache.clear()


class AIStateStore:
    """Thread-safe, size-bounded store with sliding expiry and least-recently-used eviction."""

    def __init__(self, ttl_seconds: float = 1800, max_sessions: int = 500, clock=time.time) -> None:
        self.ttl = float(ttl_seconds)
        self.max_sessions = max(1, int(max_sessions))
        self._clock = clock
        self._states: OrderedDict[str, AIState] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            self._purge(self._clock())
            return len(self._states)

    def _purge(self, now: float) -> None:
        for sid in [sid for sid, state in self._states.items() if state.expires <= now]:
            del self._states[sid]

    def get(self, sid: Any) -> AIState | None:
        if not isinstance(sid, str) or not sid:
            return None
        with self._lock:
            now = self._clock()
            self._purge(now)
            state = self._states.get(sid)
            if state is None:
                return None
            state.expires = now + self.ttl
            self._states.move_to_end(sid)
            return state

    def create(self) -> AIState:
        with self._lock:
            now = self._clock()
            self._purge(now)
            while len(self._states) >= self.max_sessions:
                self._states.popitem(last=False)
            sid = secrets.token_urlsafe(32)
            state = AIState(sid=sid, created=now, expires=now + self.ttl)
            self._states[sid] = state
            return state

    def discard(self, sid: Any) -> None:
        if isinstance(sid, str):
            with self._lock:
                self._states.pop(sid, None)
