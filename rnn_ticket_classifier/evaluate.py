"""Evaluate a saved model on labeled CSV data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from torch import nn
from torch.utils.data import DataLoader

from .checkpoint import restore_model
from .data import BatchCollator, TicketDataset
from .engine import run_epoch
from .utils import select_device, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained ticket classifier.")
    parser.add_argument("--checkpoint", default="artifacts/run/best_checkpoint.pt")
    parser.add_argument("--data", default="data/test.csv")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-sequence-length", type=int, default=80)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--output", help="Optional path for the JSON report.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    model, vocabulary, label_to_id, payload = restore_model(args.checkpoint, device)
    dataset = TicketDataset(args.data)
    unseen = sorted(set(dataset.labels).difference(label_to_id))
    if unseen:
        raise ValueError(f"Evaluation data contains labels absent from training: {unseen}")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=BatchCollator(
            vocabulary, label_to_id, args.max_sequence_length
        ),
    )
    id_to_label = {index: label for label, index in label_to_id.items()}
    result = run_epoch(model, loader, nn.CrossEntropyLoss(), device, id_to_label)
    report = {
        "checkpoint": str(Path(args.checkpoint)),
        "trained_epoch": payload.get("epoch"),
        "examples": len(dataset),
        "loss": round(result.loss, 4),
        **result.report,
    }
    print(json.dumps(report, indent=2))
    if args.output:
        write_json(report, args.output)


if __name__ == "__main__":
    main()
