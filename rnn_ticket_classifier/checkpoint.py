"""Reconstruct trained models and metadata from checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch

from .data import Vocabulary
from .models import ModelConfig, RNNTextClassifier
from .utils import load_trusted_checkpoint


def restore_model(
    checkpoint_path: str | Path, device: torch.device
) -> tuple[RNNTextClassifier, Vocabulary, dict[str, int], dict]:
    payload = load_trusted_checkpoint(checkpoint_path, device)
    required = {"model_state", "model_config", "vocabulary", "label_to_id"}
    missing = required.difference(payload)
    if missing:
        raise ValueError(f"Checkpoint is missing fields: {sorted(missing)}")

    vocabulary = Vocabulary(payload["vocabulary"])
    label_to_id = payload["label_to_id"]
    model = RNNTextClassifier(ModelConfig(**payload["model_config"]))
    model.load_state_dict(payload["model_state"])
    model.to(device)
    model.eval()
    return model, vocabulary, label_to_id, payload
