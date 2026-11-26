import numpy as np

def compute_group_relative_advantage(
    rewards: list[float]
) -> list[float]:

    rewards = np.array(rewards, dtype=float)

    if rewards.size == 0:
        return []

    if np.all(rewards == rewards[0]):
        return np.zeros_like(rewards).tolist()

    mean = np.mean(rewards)
    std = np.std(rewards)

    A = (rewards - mean) / std

    return A.tolist()
