import numpy as np

def grpo_objective(
    rhos, A, pi_theta_old, pi_theta_ref,
    epsilon=0.2, beta=0.01
) -> float:

    rhos = np.array(rhos)
    A = np.array(A)
    pi_theta_old = np.array(pi_theta_old)
    pi_theta_ref = np.array(pi_theta_ref)

    # Calculate the surrogates
    surrogate_1 = rhos * A

    clipped_rhos = np.clip(rhos, 1-epsilon, 1+epsilon)

    surrogate_2 = clipped_rhos * A

    clipped_surrogate = np.minimum(
        surrogate_1, surrogate_2
    )

    # Calculate D_KL
    pi_theta = rhos * pi_theta_old
    ratio = pi_theta_ref / pi_theta

    kl = rhos * (ratio - np.log(ratio) - 1)

    # Combine everything
    objective = clipped_surrogate - beta * kl

    return float(np.mean(objective))
