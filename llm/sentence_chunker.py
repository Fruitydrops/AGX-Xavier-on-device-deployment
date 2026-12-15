"""Turn streamed LLM text into TTS-sized spoken sentences."""

from __future__ import annotations

import re


class SentenceChunker:
    def __init__(
        self,
        min_chars: int = 8,
        max_chars: int = 36,
        first_max_chars: int | None = None,
    ) -> None:
        self.min_chars = max(1, min_chars)
        self.max_chars = max(self.min_chars, max_chars)
        self.first_max_chars = (
            None
            if first_max_chars is None or first_max_chars <= 0
            else max(self.min_chars, min(int(first_max_chars), self.max_chars))
        )
        self._buffer = ""
        self._emitted = 0

    def push(self, text: str) -> list[str]:
        self._buffer += text
        result: list[str] = []
        while True:
            boundary = self._find_boundary()
            if boundary is None:
                break
            result.append(self._buffer[:boundary].strip())
            self._emitted += 1
            self._buffer = self._buffer[boundary:].lstrip()
        return [item for item in result if item]

    def finish(self) -> list[str]:
        value = self._buffer.strip()
        self._buffer = ""
        return [value] if value else []

    def _find_boundary(self) -> int | None:
        if len(self._buffer) < self.min_chars:
            return None
        using_short_first = self._emitted == 0 and self.first_max_chars is not None
        limit = self.first_max_chars if using_short_first else self.max_chars
        punctuation = re.search(r"[。！？!?；;～~…\n]", self._buffer)
        if (
            punctuation
            and punctuation.end() >= self.min_chars
            and (not using_short_first or punctuation.end() <= limit)
        ):
            return punctuation.end()
        if len(self._buffer) >= limit:
            comma = max(
                self._buffer.rfind("，", 0, limit + 1),
                self._buffer.rfind(",", 0, limit + 1),
                self._buffer.rfind("：", 0, limit + 1),
                self._buffer.rfind(":", 0, limit + 1),
            )
            return comma + 1 if comma >= self.min_chars // 2 else limit
        return None
