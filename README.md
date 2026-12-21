# Duck vs Chicken — Neural Network from Scratch

This project contains `duck.py`, a complete **binary classifier** written in pure NumPy (no TensorFlow, PyTorch, or scikit-learn). It builds a small **deep neural network** (a 2-layer fully connected network) from scratch to classify samples as either *Duck* or *Chicken*, and trains it with **stochastic gradient descent** on a cross-entropy loss.

## Contents

- [Data](#data)
- [Neural Network Architecture](#neural-network-architecture)
- [How the Network Works](#how-the-network-works)
  - [Forward Pass](#forward-pass)
  - [Loss Function](#loss-function)
  - [Backpropagation](#backpropagation)
  - [Training Loop](#training-loop)
- [Code Walkthrough](#code-walkthrough)
- [Observed Results](#observed-results)
- [Known Quirks](#known-quirks)

## Data

The dataset consists of 8 samples, each described by 5 input features:

| # | Features | Label |
|---|----------|-------|
| 0 | `[1, 1, 1, 1, 1]` | Duck |
| 1 | `[1, 1, 1, 1, 0]` | Duck |
| 2 | `[1, 1, 1, 0, 1]` | Duck |
| 3 | `[1, 1, 1, 1, 1]` | Duck |
| 4 | `[1, 1, 0, 0, 0]` | Chicken |
| 5 | `[1, 1, 0, 0, 0]` | Chicken |
| 6 | `[1, 1, 0, 0, 1]` | Chicken |
| 7 | `[1, 1, 0, 0, 0]` | Chicken |

- `X` is a NumPy array of shape `(8, 5)`: 8 samples, 5 features each.
- `y` is a NumPy array of shape `(8, 1)`: the target label for each sample (Duck = 1, Chicken = 0).

```mermaid
flowchart LR
    X["X : (8 samples x 5 features)"] --> NN
    y["y : (8, 1)"] --> NN
    NN["Neural network<br/>(2-layer MLP: 5 → 4 → 1)"]
    NN --> H["Hidden layer (4 neurons, sigmoid)"]
    H --> O["Output layer (1 neuron, sigmoid)"]
    O --> P["Prediction p (sigmoid)"]
    P --> T{"p >= 0.5 ?"}
    T --> D["Duck"]
    T --> C["Chicken"]
```

## Neural Network Architecture

The network is a **feedforward (fully connected) neural network with one hidden layer** — i.e., a 2-layer MLP:

- **Input layer**: 5 features.
- **Hidden layer**: 4 neurons, with a **sigmoid activation** (see [`sigmoid(x)`](#code-walkthrough)).
- **Output layer**: 1 neuron, also with a sigmoid activation.
- The final output is interpreted as a probability; a prediction of `0.5` or higher is classified as *Duck*, otherwise *Chicken*.

### Architecture diagram

```mermaid
flowchart TD
    Input["Input<br/>x ∈ R⁵"] --> Linear1["Linear transformation<br/>z1 = X·W1 + b1"]
    Linear1 --> Hidden["Hidden activation<br/>h = σ(z1)"]
    Hidden --> Linear2["Linear transformation<br/>z2 = h·W2 + b2"]
    Linear2 --> Output["Output activation<br/>p = σ(z2)"]
    Output --> Classification{"Classification threshold<br/>p ≥ 0.5"}
    Classification -->|"p ≥ 0.5"| Duck["Duck"]
    Classification -->|"p < 0.5"| Chicken["Chicken"]
```

Shapes and dimensions:

| Parameter | Shape | Role |
|-----------|-------|------|
| `X` | `(8, 5)` | Input data (8 samples, 5 features) |
| `W1` | `(5, 4)` | Weights of the hidden layer (input → hidden) |
| `b1` | `(1, 4)` | Bias of the hidden layer |
| `W2` | `(4, 1)` | Weights of the output layer (hidden → output) |
| `b2` | `(1, 1)` | Bias of the output layer |
| `h` | `(8, 4)` | Hidden layer activations |
| `p` | `(8, 1)` | Output layer probabilities |

## How the Network Works

### Forward Pass

For each sample, the network computes:

$$
\begin{aligned}
z_1 &= X\,W_1 + b_1 \\
h &= \sigma(z_1) \\
z_2 &= h\,W_2 + b_2 \\
p &= \sigma(z_2)
\end{aligned}
$$

### Loss Function

The training loss is the **binary cross-entropy** (log loss), averaged over all samples:

$$
L = -\frac{1}{N} \sum_{i=1}^{N} \Big[ y_i \log p_i + (1 - y_i) \log(1 - p_i) \Big]
$$

To keep the logarithm well-defined during backprop, `p` is clipped to `[1e-7, 1 - 1e-7]`.

### Backpropagation

The gradients are derived analytically from the chain rule:

$$
\begin{aligned}
d_{\text{out}} &= \frac{p - y}{N} \\
dw_2 &= h^{\top} d_{\text{out}} \\
db_2 &= \sum_{\text{samples}} d_{\text{out}}
\end{aligned}
$$

$$
d_h = (d_{\text{out}}\,W_2^{\top}) \odot h \odot (1 - h)
$$

$$
dw_1 = X^{\top} d_h, \qquad db_1 = \sum_{\text{samples}} d_h
$$

The weights are then updated with **gradient descent**:

$$
W_1 \leftarrow W_1 - \eta\, dw_1, \qquad W_2 \leftarrow W_2 - \eta\, dw_2
$$

### Training Loop

- Learning rate: `0.5`
- Epochs: `10000`
- Every 1000 epochs, a forward pass is re-run to print the current loss.
- Classification uses a threshold: `prediction >= 0.5` → Duck, else Chicken.

```mermaid
flowchart TD
    Start["Start training loop"] --> F["forward(X) → hidden, prediction"]
    F --> B["backward(X, y, hidden, prediction) → dw1, db1, dw2, db2"]
    B --> U["W1 -= lr·dw1; W2 -= lr·dw2"]
    U --> Check{"epoch % 1000 == 0?"}
    Check -->|yes| Print["Re-run forward, compute loss, print"]
    Check -->|no| Next["Next epoch"]
    Print --> Next
```

## Code Walkthrough

### `sigmoid(x)`
A standard sigmoid activation:

$$
\sigma(x) = \frac{1}{1 + e^{-x}}
$$

### `forward(X)`
1. `hidden_input = np.dot(X, W1) + b1` — linear combination of inputs with the hidden-layer weights plus bias.
2. `hidden_output = sigmoid(hidden_input)` — apply the sigmoid activation.
3. `output_input = np.dot(hidden_output, W2) + b2` — linear combination of hidden outputs with the output-layer weights plus bias.
4. `prediction = sigmoid(output_input)` — output probability in `(0, 1)`.

Returns `(hidden_output, prediction)`.

### `calculate_loss(y, prediction)`
Computes the binary cross-entropy (same formula as [Loss Function](#loss-function)) with clipping to avoid `log(0)`.

### `backward(X, y, hidden, prediction)`
Implements backpropagation using the gradient equations defined in [Backpropagation](#backpropagation):

- Scales the output-layer error by 1/N.
- Computes the output-layer gradients `dw2` and `db2`.
- Computes the hidden-layer gradient `d_hidden`, then `dw1` and `db1`.

Returns `(dw1, db1, dw2, db2)`.

### Training loop (main section)
- Seed NumPy with `np.random.seed(42)` for reproducibility.
- Compute initial predictions and print the initial accuracy.
- For each epoch: forward → backward → update `W1` and `W2` with the computed gradients.
- Periodically (every 1000 epochs) re-run the forward pass and print the loss.
- Finally, print the learned weights/biases and the per-sample classification (expected vs. predicted class).

## Observed Results

Running `python3 duck.py` produces:

- Initial accuracy: **50.0%** (random predictions at the 0.5 threshold).
- Loss decreasing over epochs: from `0.664898` (epoch 0) down to about `0.000392` (epoch 9000).
- Final accuracy: **100.0%** — all 8 samples are classified correctly.

```
Initial Accuracy : 50.0%
Epoch 0, Loss : 0.664898
Epoch 1000, Loss : 0.004373
...
Epoch 9000, Loss : 0.000392
Final accuracy : 100.0%
Duck        Duck        Correct
Duck        Duck        Correct
Duck        Duck        Correct
Duck        Duck        Correct
chicken     chicken     Correct
chicken     chicken     Correct
chicken     chicken     Correct
chicken     chicken     Correct
```

## Known Quirks

- `db1` and `db2` are computed in `backward()` but **never applied** — the update in the training loop only adjusts `W1` and `W2`, so the biases remain at their zero initialization.
- The data has 8 samples with 5 binary features; the model is a minimal example to demonstrate the mechanics of gradient descent, forward/backward passes, and the sigmoid output layer in NumPy.
