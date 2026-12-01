
import numpy as np

def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    mask: np.ndarray = None
) -> tuple:

    # Raw attention scores
    attn_score = Q @ K.T

    # Scaling
    d_k = K.shape[-1]
    scaled = attn_score / np.sqrt(d_k)

    # Apply mask
    if mask is not None:
        scaled = np.where(mask == 0, -np.inf, scaled)

    # Stable softmax
    shifted = scaled - np.max(
        scaled, axis=-1, keepdims=True
    )

    exp_logits = np.exp(shifted)

    softmax = exp_logits / np.sum(
        exp_logits, axis=-1, keepdims=True
    )

    # Weighted sum of values
    output = softmax @ V

    return output, softmax
