"""Lab 1: inspect embeddings, padding, packing, outputs, and hidden states."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def main() -> None:
    torch.manual_seed(7)
    # Three sequences, padded to length 5. Token 0 is padding.
    tokens = torch.tensor(
        [
            [4, 8, 2, 9, 3],
            [7, 1, 5, 0, 0],
            [6, 2, 0, 0, 0],
        ]
    )
    lengths = torch.tensor([5, 3, 2])
    embedding = nn.Embedding(num_embeddings=12, embedding_dim=6, padding_idx=0)
    lstm = nn.LSTM(
        input_size=6,
        hidden_size=4,
        num_layers=2,
        batch_first=True,
        bidirectional=True,
    )

    embedded = embedding(tokens)
    packed = pack_padded_sequence(
        embedded, lengths, batch_first=True, enforce_sorted=False
    )
    packed_outputs, (hidden, cell) = lstm(packed)
    outputs, recovered_lengths = pad_packed_sequence(
        packed_outputs, batch_first=True, total_length=tokens.size(1)
    )

    print(f"tokens:            {tuple(tokens.shape)}       [batch, time]")
    print(f"embedded:          {tuple(embedded.shape)}    [batch, time, embedding]")
    print(f"outputs:           {tuple(outputs.shape)}    [batch, time, 2 * hidden]")
    print(f"hidden:            {tuple(hidden.shape)}       [layers * directions, batch, hidden]")
    print(f"cell:              {tuple(cell.shape)}       [layers * directions, batch, hidden]")
    print(f"recovered lengths: {recovered_lengths.tolist()}")

    # Reshape hidden state to make the layer and direction axes explicit.
    reshaped = hidden.reshape(2, 2, tokens.size(0), 4)
    last_layer = reshaped[-1].transpose(0, 1).reshape(tokens.size(0), 8)
    print(f"last layer states: {tuple(last_layer.shape)}    [batch, 2 * hidden]")

    assert outputs.shape == (3, 5, 8)
    assert hidden.shape == (4, 3, 4)
    assert torch.all(outputs[1, 3:] == 0), "Packed padding should unpack as zeros."
    print("\nAssertions passed. Change num_layers or bidirectional and predict the shapes.")


if __name__ == "__main__":
    main()
