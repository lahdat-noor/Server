"""Local overlapping-window stabilization against expected canonical ayahs.

This helper evaluates a bounded expectation; it does not locate arbitrary
Quran passages or independently authorize the broadcast Word Cursor."""
from __future__ import annotations

import re
import threading
from typing import Any, Iterable

from rapidfuzz import fuzz


def _normalize_arabic(text: str) -> str:
    text = str(text or "")

    text = re.sub(
        r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]",
        "",
        text,
    )

    replacements = {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ة": "ه",
    }

    for source, target in replacements.items():
        text = text.replace(source, target)

    text = re.sub(r"[^\u0600-\u06FF\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


class RollingQuranStabilizer:
    """
    Stabilizes overlapping Quran ASR windows.

    It does not search the whole Quran and does not change the tracker.
    The server gives it only the expected ayahs around the current position.
    """

    def __init__(
        self,
        normal_score: float = 82.0,
        strong_score: float = 94.0,
        required_hits: int = 2,
    ) -> None:
        self.normal_score = float(normal_score)
        self.strong_score = float(strong_score)
        self.required_hits = max(1, int(required_hits))

        self._hits: dict[str, int] = {}
        self._last_scores: dict[str, float] = {}
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
            self._last_scores.clear()

    @staticmethod
    def _key(candidate: dict[str, Any]) -> str:
        return f"{int(candidate['surah'])}:{int(candidate['ayah'])}"

    @staticmethod
    def _score(transcription: str, phrase: str) -> float:
        normalized_input = _normalize_arabic(transcription)
        normalized_phrase = _normalize_arabic(phrase)

        if not normalized_input or not normalized_phrase:
            return 0.0

        compact_input = normalized_input.replace(" ", "")
        compact_phrase = normalized_phrase.replace(" ", "")

        compact_score = fuzz.partial_ratio(
            compact_input,
            compact_phrase,
        )
        spaced_score = fuzz.partial_ratio(
            normalized_input,
            normalized_phrase,
        )

        return round(
            float(compact_score * 0.75 + spaced_score * 0.25),
            2,
        )

    def analyze(
        self,
        transcription: str,
        candidates: Iterable[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Returns the furthest stable expected ayah.

        A very strong match can be accepted immediately. Otherwise the same
        ayah must appear in two overlapping windows.
        """
        candidate_list = list(candidates)

        with self._lock:
            scored: list[dict[str, Any]] = []
            visible_keys: set[str] = set()

            for candidate in candidate_list:
                key = self._key(candidate)
                phrase = str(candidate["plain_text"])
                score = self._score(transcription, phrase)

                if score >= self.normal_score:
                    self._hits[key] = self._hits.get(key, 0) + 1
                    visible_keys.add(key)
                else:
                    self._hits[key] = 0

                self._last_scores[key] = score

                word_count = len(_normalize_arabic(phrase).split())

                # Very short ayahs are safer after two overlapping windows.
                if word_count <= 2:
                    stable = (
                        score >= self.normal_score
                        and self._hits[key] >= self.required_hits
                    )
                else:
                    stable = (
                        score >= self.strong_score
                        or (
                            score >= self.normal_score
                            and self._hits[key] >= self.required_hits
                        )
                    )

                scored.append({
                    **candidate,
                    "score": score,
                    "hits": self._hits[key],
                    "stable": stable,
                })

            # Remove stale counters that are not part of the current context.
            current_keys = {
                self._key(candidate)
                for candidate in candidate_list
            }

            for key in list(self._hits):
                if key not in current_keys:
                    self._hits.pop(key, None)
                    self._last_scores.pop(key, None)

            stable_candidates = [
                item for item in scored
                if item["stable"]
            ]

            # The furthest stable expected ayah lets the existing Catch-up
            # return any missing ayahs in their official order.
            selected = (
                stable_candidates[-1]
                if stable_candidates
                else None
            )

            return {
                "selected": selected,
                "candidates": scored,
                "transcription": transcription,
            }


rolling_quran_stabilizer = RollingQuranStabilizer()