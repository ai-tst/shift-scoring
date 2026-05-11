"""Shared feature engineering for shift scoring.

This module is imported by both the training pipeline and the inference path,
so the feature definitions and the column order (``FEATURE_COLUMNS``) must
match exactly between them.
"""

from __future__ import annotations

import math
import re

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two ``(lat, lon)`` points in kilometers."""
    if lat1 is None or lon1 is None or lat2 is None or lon2 is None:
        return 0.0
    lat1_r = math.radians(lat1)
    lat2_r = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2.0) ** 2
    c = 2.0 * math.asin(min(1.0, math.sqrt(a)))
    return EARTH_RADIUS_KM * c


_NAME_TOKEN_RE = re.compile(r"[\w\-]+", re.UNICODE)
_DIGIT_RE = re.compile(r"\D+")


def _normalize(text: str) -> str:
    return text.lower().replace("ё", "е")


def detect_personal_mention(comment: str, worker_full_name: str, worker_phone: str) -> bool:
    """Return True if ``comment`` mentions the worker by name or by last-4 phone digits.

    Name match: either the surname (first token of ``worker_full_name``) or the
    full name appears as a substring (case-insensitive, ``ё`` normalized to ``е``).
    Phone match: the last 4 digits of ``worker_phone`` appear anywhere in the
    comment after stripping non-digits from both sides.
    """
    if not comment:
        return False

    comment_norm = _normalize(comment)

    if worker_full_name:
        name_norm = _normalize(worker_full_name).strip()
        if name_norm and name_norm in comment_norm:
            return True
        tokens = _NAME_TOKEN_RE.findall(name_norm)
        if tokens:
            surname = tokens[0]
            # Require at least 3 chars to avoid spurious 2-letter hits.
            if len(surname) >= 3 and surname in comment_norm:
                return True

    if worker_phone:
        digits_only_phone = _DIGIT_RE.sub("", worker_phone)
        if len(digits_only_phone) >= 4:
            last4 = digits_only_phone[-4:]
            digits_only_comment = _DIGIT_RE.sub("", comment)
            if last4 in digits_only_comment:
                return True

    return False


# Fixed feature order shared by training and inference. DO NOT reorder.
FEATURE_COLUMNS = [
    "shifts_in_store",
    "shifts_in_profession",
    "shifts_in_store_profession",
    "is_favorite_in_store",
    "days_since_last_shift",
    "distance_km",
    "planned_payment",
    "day_of_week",
    "start_hour",
    "personal_mention",
]
