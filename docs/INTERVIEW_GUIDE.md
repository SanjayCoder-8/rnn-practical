# RNN and PyTorch interview guide

Use these prompts aloud. A strong answer names the mechanism, shape, trade-off, and failure mode. Avoid memorizing one sentence.

## Core RNN questions

### What makes an RNN recurrent?

The hidden state from time `t-1` becomes an input at time `t`, while the same weights are reused at every step. This gives the network memory and makes parameter count independent of sequence length.

### What is backpropagation through time?

The recurrence is unrolled into a time-indexed computation graph. The chain rule propagates loss gradients backward through all unrolled steps, accumulating gradients for the shared parameters.

### Why do gradients vanish or explode?

Backpropagation repeatedly multiplies by recurrent Jacobians. Products dominated by singular values below one decay; values above one grow. Saturating nonlinearities can worsen vanishing gradients.

### How do LSTMs help?

An LSTM introduces a cell state and gated additive updates. The forget gate controls retained memory, the input gate controls new content, and the output gate controls exposed state. The additive cell path improves long-range gradient flow but does not eliminate every optimization problem.

### GRU versus LSTM?

A GRU has update and reset gates and no separate cell state. It usually has fewer parameters and may train faster. LSTMs have more explicit memory control. Validation quality and deployment constraints should decide.

### RNN versus Transformer?

RNNs process time steps sequentially, maintain compact state, and naturally support streaming. Transformers expose token-to-token interactions directly and train sequence positions in parallel, but self-attention memory grows quadratically with sequence length in its basic form. Compare quality, latency, memory, data, and causality requirements.

### When is a bidirectional RNN invalid?

It is invalid for causal prediction when future observations are unavailable. It is valid for offline classification when the complete input exists before inference.

### What is truncated backpropagation through time?

A long stream is split into chunks. Hidden state passes between chunks but is detached from the prior graph, limiting memory and gradient path length. This trades long-range learning for practical training cost.

### Many-to-one versus many-to-many?

Many-to-one maps a sequence to one output, such as this ticket classifier. Many-to-many emits outputs at multiple time steps, such as tagging each token. Sequence-to-sequence models can also have different input and output lengths.

### Why does token order matter here?

Recurrence updates state in order. “cancel the refund” and “refund the cancellation” can produce different states even if their token sets match.

## PyTorch implementation questions

### What are the LSTM output shapes?

With `batch_first=True`, `output` is `[batch, time, directions * hidden]`. Both `h_n` and `c_n` are `[layers * directions, batch, hidden]`. `batch_first` does not change the hidden-state layout.

### Why use packed sequences?

Packing skips padded time steps and ensures final states correspond to actual sequence endings. It reduces wasted work and prevents padding from changing recurrent state.

### Why use `enforce_sorted=False`?

It lets the collator preserve arbitrary batch order. PyTorch sorts internally for packing. Explicit sorting can be faster in some pipelines but requires restoring original order.

### Why keep lengths on CPU?

`pack_padded_sequence` expects CPU lengths in common PyTorch versions and backends. Tokens and model parameters still run on the selected accelerator.

### Why is `padding_idx` set in `nn.Embedding`?

The padding row produces zeros and does not receive normal gradient updates. Padding still needs masks wherever later operations, such as attention, can assign it weight.

### Why no softmax before `CrossEntropyLoss`?

`CrossEntropyLoss` expects logits and computes a numerically stable log-softmax internally. Applying softmax first changes the objective and can reduce numerical stability.

### What changes between `model.train()` and `model.eval()`?

They change layer behavior, notably dropout and batch normalization. `eval()` does not disable gradients by itself; use `torch.inference_mode()` or `torch.no_grad()` as well.

### Why call `optimizer.zero_grad()`?

PyTorch accumulates parameter gradients by default. Clearing them before each independent batch prevents unintended accumulation.

### What does gradient clipping do?

Global norm clipping rescales gradients when their combined norm exceeds a threshold. It limits unstable updates but does not repair a bad architecture, corrupt data, or a severely wrong learning rate.

### Why save vocabulary and label mapping in the checkpoint?

The learned weights depend on exact token and class IDs. Rebuilding either mapping differently silently changes the meaning of model inputs or outputs.

## Project and evaluation questions

### Why macro-F1?

Macro-F1 computes F1 independently for each class and averages them equally. It exposes poor minority-class behavior that accuracy can hide.

### How do you prevent data leakage?

Fit vocabulary and preprocessing on training data only, deduplicate across splits, group related records before splitting, and leave the test set untouched until final evaluation.

### What baseline would you use?

Start with majority-class accuracy, then a keyword or bag-of-words logistic-regression classifier. A recurrent model must justify its extra cost against a simpler baseline.

### How would you handle class imbalance?

First inspect the source of imbalance and choose suitable metrics. Options include stratified collection, class-weighted loss, sampling, threshold adjustment, and targeted error analysis. Resampling can distort probability calibration.

### How would you detect overfitting?

Training loss continues to fall while validation loss rises or validation macro-F1 stalls. Check learning curves, per-class metrics, duplicated examples, and performance across multiple seeds.

### How would you tune this model correctly?

Fix the split and primary metric, establish a baseline, vary one factor first, then use a bounded search. Select on validation results, record all trials, and evaluate the test set once after decisions are frozen.

### Are attention weights explanations?

They show the model's learned pooling weights but do not prove causal importance. Validate with token removal, perturbation, counterfactuals, and examples reviewed by domain experts.

### The model has high test accuracy. Is it ready?

No. This dataset is synthetic and formulaic. Production evidence requires representative data, leakage checks, subgroup and edge-case evaluation, latency tests, confidence handling, monitoring, and operational safeguards.

### How would you evaluate confidence?

Use reliability diagrams, expected calibration error, and a held-out calibration set. Tune a low-confidence review threshold based on business costs, not merely the largest softmax value.

### How would you debug a model that never beats random chance?

Try to overfit one small batch. Inspect labels, token IDs, lengths, logits, loss, and gradients. Verify parameters change after an optimizer step. Then check split consistency and learning rate. This isolates pipeline bugs before large experiments.

## System-design follow-ups

### How would you serve it?

Version the checkpoint and tokenizer together. Validate and bound text length, batch requests where latency allows, run inference mode, expose top label and confidence, and route low-confidence cases to people. Log redacted operational metrics rather than raw sensitive text.

### What would you monitor?

Input length and vocabulary drift, unknown-token rate, label and confidence distributions, latency percentiles, errors, review rate, and delayed per-class quality when labels arrive. Define alert thresholds and rollback steps.

### How would you reduce latency?

Measure first. Consider a GRU, fewer layers, smaller dimensions, unidirectional encoding, dynamic batching, quantization, compilation or export, and CPU thread tuning. Recheck quality after every change.

### How would you support streaming?

Use a unidirectional model, preserve hidden state between chunks, define session boundaries, detach state during training as needed, and handle retries and out-of-order events. Bidirectional context and full-sequence attention are not available causally.

### What security concerns apply?

Tickets can contain personal data and prompt-like hostile text. Treat text only as model input, enforce limits, redact stored logs, control checkpoint provenance, restrict data access, and never load unknown serialized PyTorch objects.

## Coding prompts to practice

Implement these without copying from the project:

1. A tanh RNN cell from matrix operations.
2. A padded collate function returning tokens, lengths, and labels.
3. Final hidden-state extraction for a two-layer bidirectional GRU.
4. Masked attention over padded recurrent outputs.
5. A training step with zeroing, backward pass, clipping, and optimizer update.
6. A confusion matrix and macro-F1 without scikit-learn.
7. Hidden-state detachment for truncated backpropagation through time.

## How to describe this project

Use a precise structure:

1. **Problem:** route incoming support tickets among six intents.
2. **Data:** deterministic synthetic data for mechanics; clearly state its limitations.
3. **Design:** train-only vocabulary, padded batches, packed recurrence, optional masked attention.
4. **Experiments:** controlled RNN/LSTM/GRU and architecture ablations.
5. **Evaluation:** macro-F1, per-class metrics, confusion matrix, and error analysis.
6. **Operations:** reproducible checkpoints, bounded inputs, confidence fallback, drift monitoring.
7. **Next step:** repeat the protocol on licensed representative data and compare against a linear baseline and a small Transformer.
