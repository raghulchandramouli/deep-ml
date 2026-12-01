
import numpy as np

def scaled_attention_weights(Q: np.ndarray, K: np.ndarray) -> list:
    raw_attn = Q @ K.T

    d_k = K.shape[-1]

    score = raw_attn / np.sqrt(d_k)

    # Numerically stable softmax
    exp_score = np.exp(
        score - np.max(score, axis=-1, keepdims=True)
    )

    weights = exp_score / np.sum(
        exp_score, axis=-1, keepdims=True
    )

    return np.round(weights, 4).tolist()
