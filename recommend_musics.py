"""Collaborative filtering recommenders for the music app.

This module provides:
- user-based CF (`recommend_by_user_id`)
- item-based CF (`recommend_by_item_id`)

Both functions return a list of `Music` model objects.
"""

from __future__ import annotations

from collections import defaultdict
from math import sqrt
from typing import Dict, List, Sequence, Tuple

from user.models import Music, Rate


def _load_user_music_scores() -> Dict[int, Dict[int, float]]:
    """Build a nested mapping: user_id -> {music_id: rating}."""
    matrix: Dict[int, Dict[int, float]] = defaultdict(dict)
    for record in Rate.objects.select_related("user", "music").all().only("user_id", "music_id", "mark"):
        if record.user_id is not None and record.music_id is not None:
            matrix[record.user_id][record.music_id] = float(record.mark)
    return dict(matrix)


def _pearson_similarity(left: Dict[int, float], right: Dict[int, float]) -> float:
    """Compute Pearson correlation for two sparse vectors represented by dicts."""
    common = set(left.keys()) & set(right.keys())
    if not common:
        return 0.0

    n = float(len(common))
    sum1 = sum(left[item] for item in common)
    sum2 = sum(right[item] for item in common)
    sum1_sq = sum(left[item] ** 2 for item in common)
    sum2_sq = sum(right[item] ** 2 for item in common)
    products = sum(left[item] * right[item] for item in common)

    numerator = products - (sum1 * sum2 / n)
    denominator = sqrt((sum1_sq - (sum1 ** 2) / n) * (sum2_sq - (sum2 ** 2) / n))
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _fallback_hot_unrated(user_id: int, limit: int = 15) -> List[Music]:
    rated_music_ids = set(
        Rate.objects.filter(user_id=user_id).values_list("music_id", flat=True)
    )
    queryset = Music.objects.exclude(id__in=rated_music_ids).order_by("-num", "-id")
    return list(queryset[:limit])


def recommend_by_user_id(user_id: int, top_k_users: int = 20, limit: int = 15) -> List[Music]:
    """User-based collaborative filtering recommendations."""
    user_scores = _load_user_music_scores()
    target = user_scores.get(user_id)
    if not target:
        return _fallback_hot_unrated(user_id, limit=limit)

    similarities: List[Tuple[int, float]] = []
    for other_user_id, other_scores in user_scores.items():
        if other_user_id == user_id:
            continue
        sim = _pearson_similarity(target, other_scores)
        if sim > 0:
            similarities.append((other_user_id, sim))

    if not similarities:
        return _fallback_hot_unrated(user_id, limit=limit)

    similarities.sort(key=lambda x: x[1], reverse=True)
    neighbors = similarities[:top_k_users]

    candidate_scores: Dict[int, float] = defaultdict(float)
    norm: Dict[int, float] = defaultdict(float)

    for neighbor_id, sim in neighbors:
        for music_id, score in user_scores.get(neighbor_id, {}).items():
            if music_id in target:
                continue
            candidate_scores[music_id] += sim * score
            norm[music_id] += abs(sim)

    ranked_ids: List[int] = []
    if candidate_scores:
        ranked = sorted(
            (
                (music_id, candidate_scores[music_id] / norm[music_id])
                for music_id in candidate_scores
                if norm[music_id] > 0
            ),
            key=lambda x: x[1],
            reverse=True,
        )
        ranked_ids = [music_id for music_id, _ in ranked]

    results = _build_music_result(ranked_ids, limit=limit)
    if len(results) < limit:
        existing_ids = {item.id for item in results}
        for music in _fallback_hot_unrated(user_id, limit=limit * 2):
            if music.id not in existing_ids:
                results.append(music)
            if len(results) >= limit:
                break
    return results[:limit]


def recommend_by_item_id(user_id: int, limit: int = 15) -> List[Music]:
    """Item-based collaborative filtering recommendations."""
    user_scores = _load_user_music_scores()
    target = user_scores.get(user_id)
    if not target:
        return _fallback_hot_unrated(user_id, limit=limit)

    # Invert user->item to item->user ratings.
    item_users: Dict[int, Dict[int, float]] = defaultdict(dict)
    for uid, scored in user_scores.items():
        for music_id, score in scored.items():
            item_users[music_id][uid] = score

    item_score_acc: Dict[int, float] = defaultdict(float)
    item_sim_acc: Dict[int, float] = defaultdict(float)

    target_music_ids = list(target.keys())
    for rated_music_id in target_music_ids:
        rated_score = target[rated_music_id]
        for candidate_music_id, candidate_user_scores in item_users.items():
            if candidate_music_id in target:
                continue
            sim = _pearson_similarity(item_users[rated_music_id], candidate_user_scores)
            if sim <= 0:
                continue
            item_score_acc[candidate_music_id] += sim * rated_score
            item_sim_acc[candidate_music_id] += sim

    ranked_ids: List[int] = []
    if item_score_acc:
        ranked = sorted(
            (
                (music_id, item_score_acc[music_id] / item_sim_acc[music_id])
                for music_id in item_score_acc
                if item_sim_acc[music_id] > 0
            ),
            key=lambda x: x[1],
            reverse=True,
        )
        ranked_ids = [music_id for music_id, _ in ranked]

    results = _build_music_result(ranked_ids, limit=limit)
    if len(results) < limit:
        existing_ids = {item.id for item in results}
        for music in _fallback_hot_unrated(user_id, limit=limit * 2):
            if music.id not in existing_ids:
                results.append(music)
            if len(results) >= limit:
                break
    return results[:limit]


def _build_music_result(ranked_ids: Sequence[int], limit: int) -> List[Music]:
    if not ranked_ids:
        return []

    musics = {music.id: music for music in Music.objects.filter(id__in=ranked_ids)}
    ordered: List[Music] = []
    for music_id in ranked_ids:
        music = musics.get(music_id)
        if music is not None:
            ordered.append(music)
        if len(ordered) >= limit:
            break
    return ordered
