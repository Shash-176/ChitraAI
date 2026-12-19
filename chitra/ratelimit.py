"""Small in-memory rate limiter that protects the free AI allowance from abuse.

State lives in this process only, so run one Gunicorn worker (with threads).
"""

from __future__ import annotations

import threading
import time
from collections import deque

MINUTE = 60.0
DAY = 86_400.0


class RateLimiter:
    def __init__(self, per_minute: int, per_day: int, global_per_day: int, clock=time.monotonic):
        self.per_minute = per_minute
        self.per_day = per_day
        self.global_per_day = global_per_day
        self._clock = clock
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}
        self._global: deque[float] = deque()

    def hit(self, key: str) -> tuple[bool, int]:
        """Record one request for ``key``. Returns (allowed, retry_after_seconds)."""
        now = self._clock()
        with self._lock:
            self._expire(self._global, now - DAY)
            hits = self._hits.setdefault(key, deque())
            self._expire(hits, now - DAY)

            if self.global_per_day and len(self._global) >= self.global_per_day:
                return False, int(self._global[0] + DAY - now) + 1
            if self.per_day and len(hits) >= self.per_day:
                return False, int(hits[0] + DAY - now) + 1
            if self.per_minute:
                recent = [t for t in hits if t > now - MINUTE]
                if len(recent) >= self.per_minute:
                    return False, int(recent[0] + MINUTE - now) + 1

            hits.append(now)
            self._global.append(now)
            if len(self._hits) > 5000:
                self._prune(now)
            return True, 0

    def refund(self, key: str) -> None:
        """Give back the last hit, for requests that failed before reaching the AI service."""
        with self._lock:
            hits = self._hits.get(key)
            if hits:
                hits.pop()
            if self._global:
                self._global.pop()

    @staticmethod
    def _expire(hits: deque[float], cutoff: float) -> None:
        while hits and hits[0] <= cutoff:
            hits.popleft()

    def _prune(self, now: float) -> None:
        for key in [k for k, v in self._hits.items() if not v or v[-1] <= now - DAY]:
            del self._hits[key]
