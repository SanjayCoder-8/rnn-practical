"""Vanilla RNN, LSTM, and GRU classifiers with optional attention pooling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


@dataclass(frozen=True)
class ModelConfig:
    vocabulary_size: int
    number_of_classes: int
    padding_index: int
    model_type: str = "lstm"
    embedding_dim: int = 128
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.3
    bidirectional: bool = True
    attention: bool = True

    def __post_init__(self) -> None:
        if self.model_type not in {"rnn", "lstm", "gru"}:
            raise ValueError("model_type must be one of: rnn, lstm, gru")
        if self.num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RNNTextClassifier(nn.Module):
    """Classifies padded token sequences through a configurable recurrent encoder."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.num_directions = 2 if config.bidirectional else 1
        encoded_dim = config.hidden_dim * self.num_directions

        self.embedding = nn.Embedding(
            config.vocabulary_size,
            config.embedding_dim,
            padding_idx=config.padding_index,
        )
        self.embedding_dropout = nn.Dropout(config.dropout)

        recurrent_classes = {
            "rnn": nn.RNN,
            "lstm": nn.LSTM,
            "gru": nn.GRU,
        }
        recurrent_class = recurrent_classes[config.model_type]
        self.recurrent = recurrent_class(
            input_size=config.embedding_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            bidirectional=config.bidirectional,
        )

        self.attention_score = nn.Linear(encoded_dim, 1, bias=False) if config.attention else None
        self.output_dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(encoded_dim, config.number_of_classes)

    def _encode(
        self, tokens: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        embedded = self.embedding_dropout(self.embedding(tokens))
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_outputs, hidden = self.recurrent(packed)

        # LSTM returns (hidden_state, cell_state); RNN and GRU return hidden_state.
        hidden_state = hidden[0] if isinstance(hidden, tuple) else hidden

        if self.attention_score is None:
            batch_size = tokens.size(0)
            final_layer = hidden_state.reshape(
                self.config.num_layers,
                self.num_directions,
                batch_size,
                self.config.hidden_dim,
            )[-1]
            representation = final_layer.transpose(0, 1).reshape(batch_size, -1)
            return representation, None

        outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=tokens.size(1),
        )
        scores = self.attention_score(outputs).squeeze(-1)
        positions = torch.arange(tokens.size(1), device=tokens.device).unsqueeze(0)
        valid_tokens = positions < lengths.to(tokens.device).unsqueeze(1)
        scores = scores.masked_fill(~valid_tokens, torch.finfo(scores.dtype).min)
        attention_weights = torch.softmax(scores, dim=1)
        representation = torch.bmm(attention_weights.unsqueeze(1), outputs).squeeze(1)
        return representation, attention_weights

    def forward(
        self,
        tokens: torch.Tensor,
        lengths: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        representation, attention_weights = self._encode(tokens, lengths)
        logits = self.classifier(self.output_dropout(representation))
        if return_attention:
            return logits, attention_weights
        return logits
