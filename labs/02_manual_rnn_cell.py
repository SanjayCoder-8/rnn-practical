"""Lab 2: implement h_t = tanh(W_x x_t + W_h h_(t-1) + b) manually."""

import torch
from torch import nn
from torch.nn import functional as F


def manual_rnn_cell(
    input_at_t: torch.Tensor,
    previous_hidden: torch.Tensor,
    cell: nn.RNNCell,
) -> torch.Tensor:
    input_projection = F.linear(input_at_t, cell.weight_ih, cell.bias_ih)
    recurrent_projection = F.linear(previous_hidden, cell.weight_hh, cell.bias_hh)
    return torch.tanh(input_projection + recurrent_projection)


def main() -> None:
    torch.manual_seed(11)
    batch_size, time_steps, input_size, hidden_size = 2, 4, 3, 5
    sequence = torch.randn(batch_size, time_steps, input_size)
    cell = nn.RNNCell(input_size, hidden_size, nonlinearity="tanh")
    hidden = torch.zeros(batch_size, hidden_size)

    manual_states = []
    library_states = []
    library_hidden = hidden.clone()
    for time_step in range(time_steps):
        input_at_t = sequence[:, time_step, :]
        hidden = manual_rnn_cell(input_at_t, hidden, cell)
        library_hidden = cell(input_at_t, library_hidden)
        manual_states.append(hidden)
        library_states.append(library_hidden)

    manual_output = torch.stack(manual_states, dim=1)
    library_output = torch.stack(library_states, dim=1)
    maximum_error = (manual_output - library_output).abs().max().item()

    print(f"sequence shape: {tuple(sequence.shape)}")
    print(f"output shape:   {tuple(manual_output.shape)}")
    print(f"maximum difference from nn.RNNCell: {maximum_error:.10f}")
    assert torch.allclose(manual_output, library_output, atol=1e-6)
    print("The manual recurrence matches PyTorch's RNNCell.")


if __name__ == "__main__":
    main()
