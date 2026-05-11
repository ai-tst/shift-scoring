"""Stub scoring module. Real inference is added in Phase 3."""

MODEL_VERSION = "v0.0.0-stub"


def score_pair(worker_id: int, shift_id: int) -> tuple[float, dict]:
    """Returns (score, features_used). Real impl will be in Phase 3."""
    return 0.5, {}
