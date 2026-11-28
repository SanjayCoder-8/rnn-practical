"""Generate a deterministic, balanced support-ticket dataset with no downloads."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

ISSUES = {
    "account_access": [
        "I cannot log into my account",
        "the password reset link does not work",
        "my account is locked after several attempts",
        "two factor authentication is rejecting my code",
        "I forgot the email connected to my profile",
        "the sign in page keeps sending me back",
        "I need to change the phone number used for login",
        "someone may have accessed my account",
    ],
    "billing": [
        "I was charged twice for the same order",
        "my invoice has the wrong amount",
        "the card payment failed but money was taken",
        "I do not recognize a charge on my statement",
        "my discount was not applied at checkout",
        "I need a copy of last month's invoice",
        "tax was calculated incorrectly",
        "the refund has not reached my card",
    ],
    "cancellation": [
        "I want to cancel my subscription",
        "please stop the automatic renewal",
        "I need to close my account permanently",
        "cancel my trial before I am charged",
        "I no longer need the premium plan",
        "the cancellation button is missing",
        "please end the service at the end of this month",
        "I changed my mind and want to cancel the order",
    ],
    "delivery": [
        "my package has not arrived",
        "the tracking page has not updated",
        "my order was delivered to the wrong address",
        "an item is missing from the shipment",
        "the parcel arrived damaged",
        "I need to change the delivery address",
        "the courier marked my package delivered but it is not here",
        "can you tell me when my order will arrive",
    ],
    "product_support": [
        "the application crashes whenever I open it",
        "the device will not connect to wifi",
        "the latest update broke the export feature",
        "I see an error when uploading a file",
        "notifications stopped working",
        "the screen freezes during setup",
        "my data is not syncing between devices",
        "the product will not turn on",
    ],
    "sales": [
        "I would like a quote for my team",
        "which plan supports multiple users",
        "do you offer discounts for annual billing",
        "I want to schedule a product demonstration",
        "what is included in the enterprise plan",
        "can I upgrade from the basic package",
        "I need pricing for fifty employees",
        "does the premium plan include priority support",
    ],
}

OPENINGS = [
    "Hello,",
    "Hi support,",
    "Could you help me?",
    "I need help because",
    "This is urgent:",
    "Good morning,",
    "Please assist:",
    "Quick question:",
]

CLOSINGS = [
    "Please help.",
    "What should I do next?",
    "Can someone look into this?",
    "Thanks in advance.",
    "I would appreciate an update.",
    "Please respond when possible.",
    "This started yesterday.",
    "My reference number is {reference}.",
]


def make_example(label: str, randomizer: random.Random) -> str:
    opening = randomizer.choice(OPENINGS)
    issue = randomizer.choice(ISSUES[label])
    closing = randomizer.choice(CLOSINGS).format(
        reference=randomizer.randint(10_000, 99_999)
    )
    details = randomizer.choice(
        [
            "",
            " I already tried restarting.",
            " This has happened more than once.",
            " I am using the mobile app.",
            " The website shows no additional information.",
        ]
    )
    return f"{opening} {issue}.{details} {closing}".replace("..", ".")


def write_split(path: Path, examples_per_label: int, seed: int) -> None:
    randomizer = random.Random(seed)
    rows = [
        {"text": make_example(label, randomizer), "label": label}
        for label in sorted(ISSUES)
        for _ in range(examples_per_label)
    ]
    randomizer.shuffle(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic support tickets.")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--train-per-label", type=int, default=160)
    parser.add_argument("--validation-per-label", type=int, default=40)
    parser.add_argument("--test-per-label", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    counts = [args.train_per_label, args.validation_per_label, args.test_per_label]
    if any(count < 1 for count in counts):
        raise ValueError("Every split must contain at least one example per label.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_split(output_dir / "train.csv", args.train_per_label, args.seed)
    write_split(output_dir / "validation.csv", args.validation_per_label, args.seed + 1)
    write_split(output_dir / "test.csv", args.test_per_label, args.seed + 2)
    total = sum(counts) * len(ISSUES)
    print(f"Generated {total} tickets across 3 splits in {output_dir}.")


if __name__ == "__main__":
    main()
