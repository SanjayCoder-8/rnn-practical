"""Lab 3: observe vanishing/exploding gradients and gradient clipping."""

import torch


def gradient_through_time(scale: float, steps: int) -> float:
    initial_state = torch.ones(1, requires_grad=True)
    state = initial_state
    for _ in range(steps):
        state = scale * state
    state.backward()
    return float(initial_state.grad.abs())


def clipping_demo() -> tuple[float, float]:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    loss = (1000.0 * parameter).sum()
    loss.backward()
    before = float(parameter.grad.norm())
    torch.nn.utils.clip_grad_norm_([parameter], max_norm=1.0)
    after = float(parameter.grad.norm())
    return before, after


def main() -> None:
    print("Gradient magnitude d(h_T)/d(h_0) for h_t = scale * h_(t-1):")
    for scale in (0.5, 0.9, 1.0, 1.1, 1.5):
        for steps in (10, 30, 60):
            magnitude = gradient_through_time(scale, steps)
            print(f"scale={scale:.1f}, steps={steps:2d}, gradient={magnitude:.3e}")
        print()

    before, after = clipping_demo()
    print(f"Gradient norm before clipping: {before:.1f}")
    print(f"Gradient norm after clipping:  {after:.1f}")
    print("\nLSTM/GRU gates improve gradient flow; clipping limits explosions.")


if __name__ == "__main__":
    main()
