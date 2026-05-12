"""Differentiable inner optimizer steps for the meta-learning bilevel loop.

Each function performs one out-of-place update so the outer `.backward()` can
propagate through the inner update back to the rater parameters. Never use
`.mul_`, `.add_`, `.copy_`, etc. on any tensor that came in through
`fast_params` / `m_state` / `v_state` / `grads`.

SGD and Adam code paths are independent; the caller picks which one to invoke.

All dict arguments (fast_params, m_state, v_state, grads) must share the same
set of keys. Iteration order is taken from `fast_params.items()`.
"""

import torch


def sgd_update(fast_params, grads, lr):
    """One differentiable SGD step.

    Args:
        fast_params: dict[name -> tensor] current params (requires_grad=True)
        grads:       dict[name -> tensor] gradients, same keys as fast_params
        lr:          Python float, learning rate

    Returns:
        new_fast_params (dict) — out-of-place.
    """
    return {name: p - lr * grads[name] for name, p in fast_params.items()}


def adam_update(
    fast_params,
    m_state,
    v_state,
    grads,
    lr,
    step,
    weight_decay=0.0,
    beta1=0.9,
    beta2=0.999,
    eps=1e-8,
):
    """One differentiable Adam / AdamW step.

    weight_decay == 0  →  plain Adam  (matches torch.optim.Adam).
    weight_decay  > 0  →  AdamW       (matches torch.optim.AdamW, decoupled weight decay).

    Closed form (from PyTorch's _single_tensor_adam / _single_tensor_adamw):

        m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
        v_t = beta2 * v_{t-1} + (1 - beta2) * g_t ** 2
        theta_t = theta_{t-1}
                  - lr * ((m_t / (1 - beta1 ** step)) / (sqrt(v_t / (1 - beta2 ** step)) + eps)
                          + weight_decay * theta_{t-1})

    Args:
        fast_params:   dict[name -> tensor]  current params (requires_grad=True)
        m_state:       dict[name -> tensor]  Adam first moment (zero on first call)
        v_state:       dict[name -> tensor]  Adam second moment (zero on first call)
        grads:         dict[name -> tensor]  gradients, same keys as fast_params
        lr:            Python float
        step:          1-indexed inner step (pass t_iter + 1)
        weight_decay:  float; 0 = Adam, >0 = AdamW
        beta1, beta2, eps: Adam hyperparameters (torch defaults)

    Returns:
        (new_fast_params, new_m_state, new_v_state) — all dicts, out-of-place.
    """
    bc1 = 1.0 - beta1 ** step
    bc2 = 1.0 - beta2 ** step
    new_p, new_m, new_v = {}, {}, {}
    for name, p in fast_params.items():
        g = grads[name]
        m = beta1 * m_state[name] + (1.0 - beta1) * g
        v = beta2 * v_state[name] + (1.0 - beta2) * g * g
        update = (m / bc1) / ((v / bc2).sqrt() + eps)
        if weight_decay != 0:
            update = update + weight_decay * p
        new_p[name] = p - lr * update
        new_m[name] = m
        new_v[name] = v
    return new_p, new_m, new_v
