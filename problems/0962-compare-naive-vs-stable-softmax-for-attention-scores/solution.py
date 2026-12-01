import numpy as np

def compare_softmax(scores: list) -> dict:
    """Compare naive and numerically stable softmax."""

    scores = np.array(scores, dtype=np.float64)

    # Naive softmax
    exp_score = np.exp(scores)
    naive = exp_score / np.sum(exp_score)

    # Stable softmax
    shifted = scores - np.max(scores)
    exp_stable = np.exp(shifted)
    stable = exp_stable / np.sum(exp_stable)

    # Handle overflow
    if (
        not np.all(np.isfinite(exp_score))
        or not np.isfinite(np.sum(exp_score))
        or not np.all(np.isfinite(naive))
    ):
        naive = np.full(len(scores), np.nan)
        max_abs_diff = float("nan")
    else:
        max_abs_diff = np.max(np.abs(naive - stable))

    return {
        "naive": np.round(naive, 6).tolist(),
        "stable": np.round(stable, 6).tolist(),
        "max_abs_diff": round(float(max_abs_diff), 6)
    }