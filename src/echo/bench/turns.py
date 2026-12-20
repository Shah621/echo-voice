"""Evaluate end-of-turn detectors on labelled transcripts.

Each item is a transcript at a pause and whether the speaker was actually done. With the session's mapping
`required = max - p * (max - min)`, a detector trades two errors: cutting people off (a pause in an *incomplete*
turn longer than the required silence) and slow replies (silence waited after *complete* turns).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from echo.engines.turn import TurnDetector


def load_items(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


async def evaluate(
    detector: TurnDetector, items: list[dict[str, Any]], *, min_ms: int = 250, max_ms: int = 1500, pause_ms: int = 600
) -> dict[str, Any]:
    """`pause_ms`: typical mid-turn pause; an incomplete turn is cut off if its required silence is shorter."""
    scores = await asyncio.gather(*(detector.probability(it["text"], it.get("history", [])) for it in items))
    complete = [s for s, it in zip(scores, items, strict=True) if it["complete"]]
    incomplete = [s for s, it in zip(scores, items, strict=True) if not it["complete"]]

    def required(p: float) -> float:
        return max_ms - p * (max_ms - min_ms)

    tp = sum(s >= 0.5 for s in complete)
    tn = sum(s < 0.5 for s in incomplete)
    pairs = [(c, i) for c in complete for i in incomplete]
    auc = sum(1.0 if c > i else 0.5 if c == i else 0.0 for c, i in pairs) / len(pairs) if pairs else float("nan")
    return {
        "items": len(items),
        "accuracy@0.5": round((tp + tn) / len(items), 3),
        "auc": round(auc, 3),
        "mean_wait_after_complete_ms": round(sum(required(s) for s in complete) / max(1, len(complete)), 1),
        "cut_off_rate_incomplete": round(sum(required(s) <= pause_ms for s in incomplete) / max(1, len(incomplete)), 3),
        "fixed_silence_baseline": {"wait_ms": max_ms if max_ms <= pause_ms else round((min_ms + max_ms) / 2, 1)},
    }
