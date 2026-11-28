"""Run inference and inspect attention weights for one support ticket."""

from __future__ import annotations

import argparse
import json

import torch

from .checkpoint import restore_model
from .data import tokenize
from .utils import select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify one support ticket.")
    parser.add_argument("--checkpoint", default="artifacts/run/best_checkpoint.pt")
    parser.add_argument("--text", required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-sequence-length", type=int, default=80)
    parser.add_argument("--show-attention", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.top_k < 1:
        raise ValueError("top-k must be at least 1.")
    device = select_device(args.device)
    model, vocabulary, label_to_id, _ = restore_model(args.checkpoint, device)
    id_to_label = {index: label for label, index in label_to_id.items()}

    words = tokenize(args.text)[: args.max_sequence_length]
    token_ids = vocabulary.encode(words, args.max_sequence_length)
    tokens = torch.tensor([token_ids], dtype=torch.long, device=device)
    lengths = torch.tensor([len(token_ids)], dtype=torch.long)

    with torch.inference_mode():
        output = model(tokens, lengths, return_attention=True)
        if not isinstance(output, tuple):
            raise TypeError("Model returned an unexpected output.")
        logits, attention_weights = output
        probabilities = torch.softmax(logits, dim=1)[0]

    k = min(args.top_k, len(label_to_id))
    values, indices = probabilities.topk(k)
    result: dict = {
        "text": args.text,
        "predictions": [
            {"label": id_to_label[index], "probability": round(value, 4)}
            for value, index in zip(values.cpu().tolist(), indices.cpu().tolist(), strict=True)
        ],
    }
    if args.show_attention:
        if attention_weights is None:
            result["attention"] = "This checkpoint was trained without attention pooling."
        else:
            visible_words = words if words else ["<unk>"]
            weights = attention_weights[0, : len(visible_words)].cpu().tolist()
            ranked = sorted(zip(visible_words, weights, strict=True), key=lambda item: item[1], reverse=True)
            result["attention"] = [
                {"token": token, "weight": round(weight, 4)}
                for token, weight in ranked
            ]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
