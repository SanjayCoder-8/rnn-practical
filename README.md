# Practical RNN Project with PyTorch

Build, train, evaluate, and explain a recurrent neural network that routes support tickets into six intents. The same pipeline supports vanilla RNN, LSTM, and GRU encoders, with optional bidirectionality and masked attention.

This is a learning and portfolio project. It teaches the complete modeling workflow, but its generated data is not evidence of production performance or a guarantee of employment.

## What you will practice

- tokenization, train-only vocabulary construction, unknown tokens, truncation, and padding;
- variable-length batches with `pack_padded_sequence`;
- vanilla RNN, LSTM, and GRU models under one interface;
- hidden-state extraction for stacked and bidirectional models;
- masked attention pooling over recurrent outputs;
- backpropagation through time, gradient norms, and gradient clipping;
- AdamW, learning-rate scheduling, early stopping, dropout, and class weighting;
- accuracy, macro-F1, per-class metrics, and confusion matrices;
- reproducible checkpoints that include model, vocabulary, and class mappings;
- inference, top-k probabilities, and attention inspection;
- controlled experiments, error analysis, production concerns, and interview explanations.

## Architecture

```text
CSV ticket
   │
   ├─ tokenize → vocabulary IDs → truncate → pad batch
   │
Embedding [batch, time, embedding]
   │
Packed RNN / LSTM / GRU
   │
   ├─ final hidden states, or
   └─ masked attention over all valid time steps
   │
Dropout → Linear classifier → logits → CrossEntropyLoss
```

The generated labels are `account_access`, `billing`, `cancellation`, `delivery`, `product_support`, and `sales`.

## Project map

```text
rnn-pytorch-practical/
├── configs/base.json                 # default hyperparameters
├── data/                             # generated CSV splits
├── artifacts/                        # checkpoints and histories
├── rnn_ticket_classifier/
│   ├── data.py                       # tokenizer, vocabulary, dataset, collator
│   ├── models.py                     # RNN/LSTM/GRU and attention
│   ├── engine.py                     # shared train/evaluation loop
│   ├── metrics.py                    # confusion matrix and macro-F1
│   ├── checkpoint.py                 # model reconstruction
│   ├── train.py                      # training CLI
│   ├── evaluate.py                   # test CLI
│   └── predict.py                    # inference and attention CLI
├── scripts/
│   ├── generate_dataset.py           # deterministic local data
│   └── compare_models.py             # comparable three-model runs
├── labs/
│   ├── 01_sequence_shapes.py
│   ├── 02_manual_rnn_cell.py
│   └── 03_gradient_flow.py
└── docs/
    ├── RNN_CONCEPTS.md
    ├── EXERCISES.md
    └── INTERVIEW_GUIDE.md
```

## Quick start

Run every command from this project directory.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Generate 960 training, 240 validation, and 240 test examples:

```bash
python scripts/generate_dataset.py
```

Train the default bidirectional LSTM with attention:

```bash
python -m rnn_ticket_classifier.train
```

Evaluate the best checkpoint on the held-out test split:

```bash
python -m rnn_ticket_classifier.evaluate \
  --checkpoint artifacts/run/best_checkpoint.pt \
  --data data/test.csv \
  --output artifacts/run/test_report.json
```

Classify your own ticket and inspect attention weights:

```bash
python -m rnn_ticket_classifier.predict \
  --checkpoint artifacts/run/best_checkpoint.pt \
  --text "I was charged twice and need the duplicate payment refunded" \
  --show-attention
```

The training command automatically uses CUDA, then Apple MPS, then CPU. Force CPU with `--device cpu`.

## Start with the labs

```bash
python labs/01_sequence_shapes.py
python labs/02_manual_rnn_cell.py
python labs/03_gradient_flow.py
```

Do not only run them. Predict the output first, modify one variable, and explain why each shape or gradient changes.

## Compare recurrent architectures

Run comparable experiments sequentially:

```bash
python scripts/compare_models.py --epochs 6
```

Or run one model at a time:

```bash
python -m rnn_ticket_classifier.train \
  --model-type rnn \
  --output-dir artifacts/rnn

python -m rnn_ticket_classifier.train \
  --model-type gru \
  --output-dir artifacts/gru
```

Evaluate each checkpoint with the same test command. Use separate output directories so runs do not overwrite one another.

## Useful ablations

Only change one factor at first:

```bash
# Final hidden state instead of attention
python -m rnn_ticket_classifier.train --no-attention --output-dir artifacts/no_attention

# Causal direction only
python -m rnn_ticket_classifier.train --no-bidirectional --output-dir artifacts/unidirectional

# Smaller model
python -m rnn_ticket_classifier.train \
  --embedding-dim 64 --hidden-dim 64 --num-layers 1 \
  --output-dir artifacts/small

# Compensate for class imbalance in a replacement dataset
python -m rnn_ticket_classifier.train --class-weighting --output-dir artifacts/weighted
```

Record results instead of relying on memory:

| Run | Encoder | Bi | Attention | Params | Best val macro-F1 | Test macro-F1 | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| baseline | LSTM | yes | yes | fill in | fill in | fill in | default |
| ablation | LSTM | yes | no | fill in | fill in | fill in | final states |
| comparison | GRU | yes | yes | fill in | fill in | fill in | same seed |

`history.json` contains each epoch's loss, metrics, learning rate, and mean gradient norm before clipping.

## Configuration and CLI help

`configs/base.json` stores default hyperparameters. Pass another file with `--config`. Explicit command-line options take precedence over values loaded as defaults.

```bash
python -m rnn_ticket_classifier.train --help
python -m rnn_ticket_classifier.evaluate --help
python -m rnn_ticket_classifier.predict --help
```

Important controls include sequence length, vocabulary size, dimensions, layers, dropout, learning rate, weight decay, clipping threshold, early-stopping patience, directionality, and attention.

## Understand the output

Training prints:

- device and parameter count;
- vocabulary and class information;
- train and validation loss;
- accuracy and macro-F1;
- the mean gradient norm before clipping;
- learning-rate changes and early stopping;
- the best checkpoint location.

Evaluation prints per-class precision, recall, and F1 plus a confusion matrix. Matrix rows are true classes and columns are predicted classes, using the class order shown in `per_class`.

Prediction prints top-k probabilities. Softmax values are model scores, not guaranteed calibrated confidence. Attention weights are useful diagnostics, not complete causal explanations.

## Replace the generated dataset

Supply CSV files with this exact schema:

```csv
text,label
"I cannot sign in after changing my phone",account_access
"Where is order 8241?",delivery
```

Then point training at them:

```bash
python -m rnn_ticket_classifier.train \
  --train-data path/to/train.csv \
  --validation-data path/to/validation.csv \
  --output-dir artifacts/real_data
```

Before using real data:

1. verify its license and permitted use;
2. remove personal and confidential information;
3. deduplicate before splitting;
4. split related users or conversations as groups to prevent leakage;
5. inspect label balance and ambiguous labels;
6. establish majority-class and bag-of-words baselines;
7. keep the test set untouched until final model selection.

The local generator intentionally uses repeated phrase patterns. High scores mainly show that the pipeline can learn those patterns.

## Recommended learning order

1. Run the labs and read `docs/RNN_CONCEPTS.md`.
2. Train and evaluate the default model.
3. Inspect custom predictions and errors.
4. Complete the controlled RNN/LSTM/GRU comparison.
5. Perform attention, direction, depth, and width ablations.
6. Work through `docs/EXERCISES.md`.
7. Answer `docs/INTERVIEW_GUIDE.md` aloud and reimplement its coding prompts.
8. Replace synthetic data and compare with a simple non-neural baseline.

## Debugging checklist

If training fails or quality stays near random:

- confirm all CSV paths and required columns;
- print one batch and verify token, length, and label shapes;
- check that sequence lengths exclude padding;
- try to overfit one small batch;
- check that gradients are finite and parameters change;
- lower the learning rate if loss is unstable;
- inspect unknown-token rate on validation data;
- verify label mappings match across splits;
- distinguish a data problem from an architecture problem.

## Interview and portfolio use

Be ready to draw the recurrence, explain tensor shapes, compare gates, describe packed sequences, diagnose gradient failures, justify macro-F1, and discuss why bidirectionality may violate streaming requirements.

A truthful resume bullet should include measurements you produced, for example:

> Built a PyTorch support-ticket classifier comparing RNN, LSTM, and GRU encoders; implemented packed variable-length batches, masked attention, gradient clipping, reproducible checkpointing, and per-class evaluation, then measured **[your result]** macro-F1 and **[your latency]** on **[your dataset]**.

Replace every bracket with your measured result. Do not present synthetic-data quality as production evidence.

A good repository demonstration takes five minutes:

1. state the routing problem and data limitation;
2. draw the model and name tensor shapes;
3. show one controlled comparison;
4. explain one failure from the confusion matrix;
5. classify a new ticket and discuss attention cautiously;
6. close with production safeguards and the next experiment.

## Security note

Only load checkpoints you created or obtained from a trusted source. PyTorch model files are serialized artifacts and should be treated like executable dependencies. Real support tickets may contain sensitive data; do not log or publish raw text without authorization and redaction.
