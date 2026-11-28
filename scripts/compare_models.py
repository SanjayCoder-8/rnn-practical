"""Train comparable RNN, LSTM, and GRU runs sequentially."""

from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a three-model RNN benchmark.")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args()

    for model_type in ("rnn", "lstm", "gru"):
        print(f"\n{'=' * 20} {model_type.upper()} {'=' * 20}", flush=True)
        command = [
            sys.executable,
            "-m",
            "rnn_ticket_classifier.train",
            "--model-type",
            model_type,
            "--epochs",
            str(args.epochs),
            "--device",
            args.device,
            "--output-dir",
            f"artifacts/{model_type}",
        ]
        subprocess.run(command, check=True)

    print("\nEvaluate each checkpoint on data/test.csv and record the trade-offs.")


if __name__ == "__main__":
    main()
