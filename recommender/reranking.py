"""Diversity-aware maximal marginal relevance reranking."""

from __future__ import annotations

import numpy as np


def genre_tokens(raw_genres: str) -> set[str]:
    return {genre for genre in raw_genres.split("|") if genre and genre != "(no genres listed)"}


def jaccard_similarity(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    return len(left & right) / len(left | right)


def mmr_rerank(
    candidate_indices: np.ndarray,
    relevance: np.ndarray,
    genres: list[str],
    limit: int,
    relevance_weight: float = 0.85,
) -> list[int]:
    if not 0.0 <= relevance_weight <= 1.0:
        raise ValueError("relevance_weight must be between zero and one")
    remaining = list(map(int, candidate_indices))
    selected: list[int] = []
    genre_sets = {index: genre_tokens(genres[index]) for index in remaining}

    while remaining and len(selected) < limit:
        best_index = remaining[0]
        best_score = -np.inf
        for index in remaining:
            maximum_similarity = max(
                (jaccard_similarity(genre_sets[index], genre_sets[picked]) for picked in selected),
                default=0.0,
            )
            diversity = 1.0 - maximum_similarity
            score = (
                relevance_weight * float(relevance[index]) + (1.0 - relevance_weight) * diversity
            )
            if score > best_score:
                best_score = score
                best_index = index
        selected.append(best_index)
        remaining.remove(best_index)
    return selected
