# RNN concepts you should be able to explain

## 1. The sequence problem

A feed-forward network treats each input independently. A recurrent network carries a hidden state through time:

```text
h_t = tanh(W_x x_t + W_h h_(t-1) + b)
y_t = W_y h_t + c
```

The same weights are reused at every time step. This parameter sharing lets the model accept different sequence lengths and learn order-sensitive patterns.

In this project, each token becomes an embedding `x_t`. The recurrent encoder converts the token sequence into contextual hidden states. A classifier maps one pooled representation to a ticket label.

## 2. Important tensor shapes

With `batch_first=True`:

- token IDs: `[batch, time]`
- embeddings: `[batch, time, embedding_dim]`
- recurrent outputs: `[batch, time, hidden_dim * directions]`
- final hidden state: `[layers * directions, batch, hidden_dim]`
- logits: `[batch, classes]`

For an LSTM, PyTorch returns both `h_n` and `c_n`. A GRU and vanilla RNN return only `h_n`.

Run `python labs/01_sequence_shapes.py`, then change the number of layers, hidden size, and direction setting. Predict every shape before running it again.

## 3. Embeddings

An embedding table learns one dense vector per vocabulary item. Its shape is `[vocabulary_size, embedding_dim]`. The input tensor contains integer IDs and must have dtype `torch.long`.

This project reserves ID 0 for `<pad>` and ID 1 for `<unk>`. The vocabulary is built from training data only. Building it from validation or test data leaks information.

## 4. Variable-length sequences

A mini-batch needs a rectangular tensor, so shorter sequences are padded. Processing padding through a recurrent network wastes computation and can contaminate the final state.

`pack_padded_sequence` tells PyTorch the true lengths. `pad_packed_sequence` reconstructs padded per-step outputs when attention needs them. Length tensors are kept on the CPU because packing expects CPU lengths in common PyTorch configurations.

The collator performs four operations:

1. tokenize text;
2. map tokens to IDs;
3. truncate long tickets;
4. pad each batch only to that batch's longest sequence.

## 5. Backpropagation through time

Unrolling a recurrent network turns it into a deep computation graph with one layer per time step. Backpropagation through time applies the chain rule through that graph.

Repeated Jacobian multiplication creates two common failures:

- values below one shrink gradients toward zero;
- values above one grow gradients rapidly.

Run `python labs/03_gradient_flow.py` to observe both. The training loop records the mean gradient norm and clips gradients before each optimizer step.

Truncated backpropagation through time detaches hidden state every fixed number of steps. It is useful for very long streams and language modeling. This classifier processes each short ticket as one sequence, so it does not truncate.

## 6. Vanilla RNN, LSTM, and GRU

### Vanilla RNN

A vanilla RNN has the simplest recurrence and the fewest operations. It is fast but has difficulty retaining information across long distances because gradients vanish or explode.

### LSTM

An LSTM maintains a cell state and uses input, forget, and output gates. The cell-state path gives gradients a more direct route through time. LSTMs are expressive but have more parameters and computation.

### GRU

A GRU combines memory and hidden state and uses update and reset gates. It often performs similarly to an LSTM with fewer parameters. The right choice is empirical.

Interview-quality answer: compare validation quality, latency, memory, sequence length, and training stability. Do not claim one architecture is always best.

## 7. Bidirectionality

A bidirectional encoder reads the sequence from left to right and right to left, then concatenates both representations. It works well when the entire ticket is available before prediction.

It is inappropriate for causal streaming, where future tokens do not exist yet. A bidirectional model also doubles the recurrent output width and increases cost.

## 8. Multiple recurrent layers and dropout

Stacked recurrent layers let higher layers model patterns over lower-level sequence features. They also increase optimization difficulty and latency.

PyTorch's recurrent `dropout` applies between stacked layers, not within a single layer. This project separately applies dropout to embeddings and to the pooled representation. When `num_layers=1`, recurrent dropout is set to zero.

## 9. Pooling and attention

Without attention, the classifier uses final hidden states from the last recurrent layer. In a bidirectional model, it concatenates the forward and backward states.

With attention, the model learns one score per valid time step, masks padding, applies softmax, and computes a weighted sum of recurrent outputs:

```text
a_t = softmax(score(h_t))
context = sum_t a_t h_t
```

Attention weights can help inspect model behavior, but they are not a complete causal explanation. Use counterfactual tests and error analysis as well.

## 10. Loss, logits, and probabilities

The classifier returns raw logits. `CrossEntropyLoss` combines log-softmax and negative log likelihood, so training code must not apply softmax first. Inference applies softmax to produce class probabilities.

For imbalanced data, accuracy can hide poor minority-class performance. This project reports per-class precision, recall, F1, macro-F1, and a confusion matrix. Optional inverse-frequency class weighting changes the training loss.

## 11. Optimization controls

- **AdamW:** adaptive updates with decoupled weight decay.
- **Gradient clipping:** limits the global gradient norm.
- **ReduceLROnPlateau:** lowers learning rate when validation macro-F1 stalls.
- **Early stopping:** keeps the best checkpoint and stops after repeated non-improvement.
- **Reproducible seed:** controls Python and PyTorch random number generation.

Reproducibility across different hardware and library versions is not always bit-for-bit exact.

## 12. Common data and modeling mistakes

- Fitting vocabulary or preprocessing rules on all splits.
- Passing padded lengths instead of true lengths.
- Applying softmax before `CrossEntropyLoss`.
- Reading the wrong axis from `h_n` in multilayer or bidirectional models.
- Forgetting `model.eval()` at inference.
- Forgetting `optimizer.zero_grad()` and unintentionally accumulating gradients.
- Comparing models with different splits or evaluation metrics.
- Reporting only synthetic-data results as if they reflect production quality.
- Loading an untrusted `.pt` file. Serialized model files may be unsafe; load only trusted checkpoints.

## 13. When RNNs are still useful

RNNs can be sensible for small datasets, low-memory deployments, compact streaming models, time series, embedded systems, and situations where recurrence matches the problem structure. Transformers train in parallel and usually model long-range language dependencies better, but their memory and latency profiles differ.

A strong engineer can choose based on constraints rather than fashion.

## 14. Moving from this project to production

A production version needs:

- real, consented, representative tickets;
- redaction and retention rules for personal data;
- versioned preprocessing and label definitions;
- calibration and a low-confidence human-review route;
- drift, latency, and per-class quality monitoring;
- model registry and rollback support;
- adversarial and out-of-distribution evaluation;
- batch or online serving with bounded input length.

The synthetic generator teaches mechanics. It does not establish real-world performance.
