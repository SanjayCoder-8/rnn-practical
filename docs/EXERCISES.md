# Hands-on exercise path

Complete these in order. Record every experiment in a table with the hypothesis, changed variable, validation macro-F1, test macro-F1, parameter count, and training time.

## Level 1: Understand the tensors

1. Run all three files in `labs/`.
2. In `01_sequence_shapes.py`, switch from two directions to one and predict every changed shape.
3. In `02_manual_rnn_cell.py`, remove `W_h h_(t-1)` and describe what sequence information is lost.
4. Draw the computation graph for three time steps by hand.

**You are done when:** you can explain every axis of `outputs`, `h_n`, and `c_n` without executing the code.

## Level 2: Establish a baseline

1. Generate the data and train the default LSTM.
2. Save test metrics and inspect the confusion matrix.
3. Predict five tickets you write yourself.
4. Inspect attention and identify one sensible and one questionable token ranking.
5. Read 20 incorrect or low-confidence predictions and group failure types.

**You are done when:** you can distinguish training, validation, and test responsibilities and explain why macro-F1 is reported.

## Level 3: Controlled architecture comparison

Train `rnn`, `lstm`, and `gru` with the same seed, split, dimensions, batch size, and epoch budget. Compare:

- parameter count;
- best validation macro-F1;
- held-out test macro-F1;
- epochs to convergence;
- mean gradient norm;
- inference latency for 1 and 128 tickets.

Then compare these ablations one at a time:

- attention versus final hidden state;
- unidirectional versus bidirectional;
- one versus two recurrent layers;
- hidden dimensions 32, 64, 128, and 256;
- gradient clipping thresholds 0.25, 1.0, and 5.0.

**You are done when:** every conclusion is backed by a controlled comparison rather than one run.

## Level 4: Debugging drills

Introduce and diagnose each bug:

1. Use padded sequence length for every example.
2. Remove the attention padding mask.
3. apply softmax before `CrossEntropyLoss`;
4. fit vocabulary on all three splits;
5. evaluate while the model remains in training mode;
6. stop clearing gradients before optimizer steps.

For each bug, write the symptom, cause, method of diagnosis, and fix.

## Level 5: Make the data realistic

Replace generated data with a public or employer-approved dataset. Keep CSV columns named `text` and `label`.

Before training:

- document the source and license;
- check duplicate and near-duplicate leakage across splits;
- inspect label balance and text-length percentiles;
- remove personal information;
- define how ambiguous examples are labeled;
- create a simple majority-class or keyword baseline.

Do not tune repeatedly against the test set. Freeze it until final evaluation.

## Level 6: Add one meaningful feature

Choose one:

- pretrained embeddings with a frozen/unfrozen comparison;
- character-level input for misspellings;
- hierarchical RNN for long multi-paragraph tickets;
- confidence threshold and human-review fallback;
- probability calibration;
- TorchScript or ONNX export with output-parity checking;
- a FastAPI endpoint with input validation and bounded request size.

Write a short design note before implementation. Include the problem, constraints, alternatives, chosen design, and measurable acceptance criteria.

## Level 7: Portfolio presentation

Prepare a repository summary containing:

1. problem and user value;
2. data source and limitations;
3. architecture diagram;
4. experimental protocol;
5. baseline and ablation table;
6. confusion matrix and error taxonomy;
7. latency and memory numbers;
8. production risks and next steps.

Be precise in interviews. Say “the model reached X macro-F1 on a held-out synthetic test set,” not “the model is production ready.”

## Suggested stretch problem: sequence generation

Build a character-level language model using `nn.LSTM`. This adds next-token targets, teacher forcing, hidden-state detachment, truncated backpropagation through time, temperature sampling, and perplexity. Keep it separate from the classifier so each project has one clear purpose.
