"""Shared training and evaluation loops."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import classification_report
from .models import RNNTextClassifier


@dataclass
class EpochResult:
    loss: float
    accuracy: float
    macro_f1: float
    report: dict
    mean_gradient_norm: float | None = None


def run_epoch(
    model: RNNTextClassifier,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    id_to_label: dict[int, str],
    optimizer: torch.optim.Optimizer | None = None,
    gradient_clip: float = 1.0,
) -> EpochResult:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_examples = 0
    all_targets: list[int] = []
    all_predictions: list[int] = []
    gradient_norms: list[float] = []

    for batch in loader:
        tokens = batch["tokens"].to(device)
        lengths = batch["lengths"]
        labels = batch["labels"].to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(tokens, lengths)
            if not isinstance(logits, torch.Tensor):
                raise TypeError("Model returned an unexpected output.")
            loss = loss_function(logits, labels)
            if training:
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                gradient_norms.append(float(norm))
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size
        all_targets.extend(labels.detach().cpu().tolist())
        all_predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())

    report = classification_report(all_targets, all_predictions, id_to_label)
    return EpochResult(
        loss=total_loss / total_examples,
        accuracy=report["accuracy"],
        macro_f1=report["macro_f1"],
        report=report,
        mean_gradient_norm=(
            sum(gradient_norms) / len(gradient_norms) if gradient_norms else None
        ),
    )
