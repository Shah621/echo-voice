"""Cut a streaming LLM response into speakable chunks as early as possible.

TTS quality needs whole clauses; latency needs the first chunk fast. The first chunk may end at a comma once
it is long enough; later chunks end at sentence boundaries. Abbreviations, initials and decimals never split.
"""

from __future__ import annotations

import re

_ABBREV = {
    "mr",
    "mrs",
    "ms",
    "dr",
    "prof",
    "sr",
    "jr",
    "st",
    "vs",
    "etc",
    "e.g",
    "i.e",
    "inc",
    "ltd",
    "co",
    "no",
    "approx",
    "dept",
    "est",
    "fig",
    "jan",
    "feb",
    "mar",
    "apr",
    "jun",
    "jul",
    "aug",
    "sep",
    "sept",
    "oct",
    "nov",
    "dec",
    "mon",
    "tue",
    "wed",
    "thu",
    "fri",
    "sat",
    "sun",
    "a.m",
    "p.m",
    "u.s",
}
_END = re.compile(r"[.!?]+[\"')\]]*(?=\s)|[\n]+")
_SOFT = re.compile(r"[,;:—–](?=\s)")


class SentenceChunker:
    def __init__(self, *, min_chars: int = 16, first_soft_chars: int = 40, max_chars: int = 240) -> None:
        self.min_chars = min_chars
        self.first_soft_chars = first_soft_chars
        self.max_chars = max_chars
        self.buf = ""
        self.emitted = 0

    def push(self, delta: str) -> list[str]:
        self.buf += delta
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            chunk, self.buf = self.buf[:cut].strip(), self.buf[cut:].lstrip()
            if chunk:
                out.append(chunk)
                self.emitted += 1
        return out

    def flush(self) -> str | None:
        rest, self.buf = self.buf.strip(), ""
        if rest:
            self.emitted += 1
            return rest
        return None

    def _find_cut(self) -> int | None:
        b = self.buf
        for m in _END.finditer(b):
            end = m.end()
            if end < self.min_chars and "\n" not in m.group(0):
                continue
            if m.group(0).startswith(".") and self._is_abbrev_or_number(b, m.start()):
                continue
            return end
        if self.emitted == 0 and len(b) >= self.first_soft_chars:
            soft = [m.end() for m in _SOFT.finditer(b) if m.end() >= self.min_chars]
            if soft:
                return soft[0]
        if len(b) > self.max_chars:
            space = b.rfind(" ", 0, self.max_chars)
            return space if space > self.min_chars else self.max_chars
        return None

    @staticmethod
    def _is_abbrev_or_number(b: str, dot: int) -> bool:
        word = re.search(r"([\w.]+)$", b[:dot])
        w = word.group(1).lower() if word else ""
        if w in _ABBREV or (len(w) == 1 and w.isalpha()):
            return True
        return dot + 1 < len(b) and b[dot - 1 : dot].isdigit() and b[dot + 1 : dot + 2].isdigit()
