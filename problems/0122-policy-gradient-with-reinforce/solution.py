import torch

def compute_policy_gradient(
    theta: torch.Tensor,
    episodes: list[list[tuple[int, int, float]]]
) -> torch.Tensor:

    gradients = torch.zeros_like(theta)

    # Softmax policy
    probs = torch.softmax(theta, dim=1)

    for episode in episodes:
        G = 0.0

        for state, action, reward in reversed(episode):
            G += reward

            grad_log_policy = -probs[state].clone()
            grad_log_policy[action] += 1

            gradients[state] += grad_log_policy * G

    return gradients / len(episodes)
