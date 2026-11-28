"""Command-line training entry point."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import BatchCollator, TicketDataset, Vocabulary
from .engine import run_epoch
from .models import ModelConfig, RNNTextClassifier
from .utils import atomic_torch_save, select_device, set_seed, write_json


def parse_args() -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default="configs/base.json")
    known, _ = pre_parser.parse_known_args()
    config_path = Path(known.config)
    defaults = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}

    parser = argparse.ArgumentParser(
        description="Train an RNN, LSTM, or GRU support-ticket classifier."
    )
    parser.add_argument("--config", default=known.config)
    parser.add_argument("--train-data", default="data/train.csv")
    parser.add_argument("--validation-data", default="data/validation.csv")
    parser.add_argument("--output-dir", default="artifacts/run")
    parser.add_argument("--model-type", choices=["rnn", "lstm", "gru"], default="lstm")
    parser.add_argument("--embedding-dim", type=int, default=defaults.get("embedding_dim", 128))
    parser.add_argument("--hidden-dim", type=int, default=defaults.get("hidden_dim", 128))
    parser.add_argument("--num-layers", type=int, default=defaults.get("num_layers", 2))
    parser.add_argument("--dropout", type=float, default=defaults.get("dropout", 0.3))
    parser.add_argument(
        "--bidirectional",
        action=argparse.BooleanOptionalAction,
        default=defaults.get("bidirectional", True),
    )
    parser.add_argument(
        "--attention",
        action=argparse.BooleanOptionalAction,
        default=defaults.get("attention", True),
    )
    parser.add_argument("--batch-size", type=int, default=defaults.get("batch_size", 64))
    parser.add_argument("--epochs", type=int, default=defaults.get("epochs", 12))
    parser.add_argument(
        "--learning-rate", type=float, default=defaults.get("learning_rate", 1e-3)
    )
    parser.add_argument(
        "--weight-decay", type=float, default=defaults.get("weight_decay", 1e-4)
    )
    parser.add_argument(
        "--gradient-clip", type=float, default=defaults.get("gradient_clip", 1.0)
    )
    parser.add_argument("--patience", type=int, default=defaults.get("patience", 3))
    parser.add_argument(
        "--min-frequency", type=int, default=defaults.get("min_frequency", 1)
    )
    parser.add_argument(
        "--max-vocabulary-size",
        type=int,
        default=defaults.get("max_vocabulary_size", 10_000),
    )
    parser.add_argument(
        "--max-sequence-length",
        type=int,
        default=defaults.get("max_sequence_length", 80),
    )
    parser.add_argument("--seed", type=int, default=defaults.get("seed", 42))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument(
        "--class-weighting",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Weight cross-entropy inversely by training-label frequency.",
    )
    return parser.parse_args()


def build_class_weights(labels: list[str], label_to_id: dict[str, int]) -> torch.Tensor:
    counts = Counter(labels)
    total = len(labels)
    number_of_classes = len(label_to_id)
    weights = [total / (number_of_classes * counts[label]) for label in label_to_id]
    return torch.tensor(weights, dtype=torch.float32)


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise ValueError("epochs, batch-size, and patience must be positive.")
    if args.gradient_clip <= 0:
        raise ValueError("gradient-clip must be positive.")

    set_seed(args.seed)
    device = select_device(args.device)
    train_dataset = TicketDataset(args.train_data)
    validation_dataset = TicketDataset(args.validation_data)

    vocabulary = Vocabulary.build(
        train_dataset.texts,
        min_frequency=args.min_frequency,
        max_size=args.max_vocabulary_size,
    )
    labels = sorted(set(train_dataset.labels))
    label_to_id = {label: index for index, label in enumerate(labels)}
    id_to_label = {index: label for label, index in label_to_id.items()}
    unseen = sorted(set(validation_dataset.labels).difference(label_to_id))
    if unseen:
        raise ValueError(f"Validation data contains unseen labels: {unseen}")

    collator = BatchCollator(vocabulary, label_to_id, args.max_sequence_length)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    model_config = ModelConfig(
        vocabulary_size=len(vocabulary),
        number_of_classes=len(label_to_id),
        padding_index=vocabulary.pad_id,
        model_type=args.model_type,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        bidirectional=args.bidirectional,
        attention=args.attention,
    )
    model = RNNTextClassifier(model_config).to(device)
    class_weights = (
        build_class_weights(train_dataset.labels, label_to_id).to(device)
        if args.class_weighting
        else None
    )
    loss_function = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_checkpoint.pt"
    history: list[dict] = []
    best_f1 = -1.0
    epochs_without_improvement = 0

    print(
        json.dumps(
            {
                "device": str(device),
                "model_type": args.model_type,
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
                "vocabulary_size": len(vocabulary),
                "classes": labels,
                "train_examples": len(train_dataset),
                "validation_examples": len(validation_dataset),
            },
            indent=2,
        )
    )

    for epoch in range(1, args.epochs + 1):
        train_result = run_epoch(
            model,
            train_loader,
            loss_function,
            device,
            id_to_label,
            optimizer=optimizer,
            gradient_clip=args.gradient_clip,
        )
        validation_result = run_epoch(
            model, validation_loader, loss_function, device, id_to_label
        )
        scheduler.step(validation_result.macro_f1)

        epoch_record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": round(train_result.loss, 4),
            "train_accuracy": train_result.accuracy,
            "train_macro_f1": train_result.macro_f1,
            "mean_gradient_norm_before_clipping": round(
                train_result.mean_gradient_norm or 0.0, 4
            ),
            "validation_loss": round(validation_result.loss, 4),
            "validation_accuracy": validation_result.accuracy,
            "validation_macro_f1": validation_result.macro_f1,
        }
        history.append(epoch_record)
        print(json.dumps(epoch_record))
        write_json(history, output_dir / "history.json")

        if validation_result.macro_f1 > best_f1:
            best_f1 = validation_result.macro_f1
            epochs_without_improvement = 0
            atomic_torch_save(
                {
                    "format_version": 1,
                    "model_state": model.state_dict(),
                    "model_config": model_config.to_dict(),
                    "vocabulary": vocabulary.itos,
                    "label_to_id": label_to_id,
                    "best_validation_report": validation_result.report,
                    "training_arguments": vars(args),
                    "epoch": epoch,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping after epoch {epoch}.")
                break

    print(f"Best validation macro-F1: {best_f1:.4f}")
    print(f"Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
