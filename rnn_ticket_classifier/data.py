"""Tokenization, vocabulary building, CSV loading, and padded mini-batches."""

from __future__ import annotations

import csv
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[!?]", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Lowercase and split text with a small, dependency-free tokenizer."""
    return TOKEN_PATTERN.findall(text.lower())


class Vocabulary:
    """Maps tokens to integer IDs, with stable PAD and UNK IDs."""

    def __init__(self, tokens: Sequence[str]) -> None:
        if len(tokens) < 2 or tokens[0] != PAD_TOKEN or tokens[1] != UNK_TOKEN:
            raise ValueError("Vocabulary must begin with <pad> and <unk>.")
        if len(tokens) != len(set(tokens)):
            raise ValueError("Vocabulary tokens must be unique.")
        self.itos = list(tokens)
        self.stoi = {token: index for index, token in enumerate(self.itos)}

    @classmethod
    def build(
        cls,
        texts: Iterable[str],
        min_frequency: int = 1,
        max_size: int = 10_000,
    ) -> Vocabulary:
        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1.")
        if max_size < 2:
            raise ValueError("max_size must leave room for PAD and UNK.")
        counts = Counter(token for text in texts for token in tokenize(text))
        # Sorting ties alphabetically makes experiments reproducible.
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        selected = [token for token, count in ranked if count >= min_frequency]
        return cls([PAD_TOKEN, UNK_TOKEN, *selected[: max_size - 2]])

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK_TOKEN]

    def encode(self, tokens: Sequence[str], max_length: int) -> list[int]:
        clipped = list(tokens[:max_length])
        if not clipped:
            return [self.unk_id]
        return [self.stoi.get(token, self.unk_id) for token in clipped]

    def __len__(self) -> int:
        return len(self.itos)


class TicketDataset(Dataset[dict[str, str]]):
    """Loads ticket text and labels from a CSV file."""

    def __init__(self, csv_path: str | Path) -> None:
        self.path = Path(csv_path)
        if not self.path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.path}. Run scripts/generate_dataset.py first."
            )
        with self.path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or not {"text", "label"}.issubset(reader.fieldnames):
                raise ValueError(f"{self.path} must contain 'text' and 'label' columns.")
            self.records = [
                {"text": row["text"].strip(), "label": row["label"].strip()}
                for row in reader
                if row["text"].strip() and row["label"].strip()
            ]
        if not self.records:
            raise ValueError(f"{self.path} contains no valid records.")

    @property
    def texts(self) -> list[str]:
        return [record["text"] for record in self.records]

    @property
    def labels(self) -> list[str]:
        return [record["label"] for record in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, str]:
        return self.records[index]


class BatchCollator:
    """Numericalizes, truncates, pads, and batches variable-length tickets."""

    def __init__(
        self,
        vocabulary: Vocabulary,
        label_to_id: dict[str, int],
        max_sequence_length: int,
    ) -> None:
        self.vocabulary = vocabulary
        self.label_to_id = label_to_id
        self.max_sequence_length = max_sequence_length

    def __call__(self, records: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        sequences: list[torch.Tensor] = []
        labels: list[int] = []
        for record in records:
            if record["label"] not in self.label_to_id:
                raise ValueError(f"Unknown label in dataset: {record['label']}")
            token_ids = self.vocabulary.encode(
                tokenize(record["text"]), self.max_sequence_length
            )
            sequences.append(torch.tensor(token_ids, dtype=torch.long))
            labels.append(self.label_to_id[record["label"]])

        lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
        tokens = pad_sequence(
            sequences, batch_first=True, padding_value=self.vocabulary.pad_id
        )
        return {
            "tokens": tokens,
            "lengths": lengths,
            "labels": torch.tensor(labels, dtype=torch.long),
        }
