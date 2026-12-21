import numpy as np 

X = np.array([
    [1, 1, 1, 1, 1],
    [1, 1, 1, 1, 0],
    [1, 1, 1, 0, 1],
    [1, 1, 1, 1, 1],
    [1, 1, 0, 0, 0],
    [1, 1, 0, 0, 0],
    [1, 1, 0, 0, 1],
    [1, 1, 0, 0, 0]
])

y = np.array([
    [1],
    [1],
    [1],
    [1],
    [0],
    [0],
    [0],
    [0]
])


np.random.seed(42)

W1 = np.random.randn(5, 4)
b1 = np.zeros((1, 4))

W2 = np.random.randn(4, 1)
b2 = np.zeros((1, 1))

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def forward(X):
    hidden_input = np.dot(X, W1) + b1 
    hidden_output = sigmoid(hidden_input)

    output_input = np.dot(hidden_output, W2) + b2
    prediction = sigmoid(output_input)

    return hidden_output, prediction

def calculate_loss(y, prediction):
    epsilon = 1e-7
    prediction = np.clip(prediction, epsilon, 1 - epsilon)
    loss = -np.mean(
        y * np.log(prediction) + 
        (1 - y) * np.log(1 - prediction)
    )
    return loss

def backward(X, y, hidden, prediction):
    d_output = (prediction - y) / len(X)
    dw2 = np.dot(hidden.T, d_output)
    db2 = np.sum(d_output, axis=0, keepdims=True)
    d_hidden = (
        np.dot(d_output, W2.T) * hidden * (1-hidden)

    )
    dw1 = np.dot(X.T, d_hidden)
    db1 = np.sum(d_hidden, axis=0, keepdims=True)

    return dw1, db1, dw2, db2

learning_rate = 0.5 
epochs = 10000

_, initial_predictions = forward(X)

initial_classes = (initial_predictions >= 0.5 ).astype(int)
initial_accuracy = np.mean(initial_classes == y) * 100

print(f"Initial Accuracy : {initial_accuracy:.1f}%")

for epoch in range(epochs):
    hidden, prediction = forward(X)
    dw1, db1, dw2, db2 = backward(X, y, hidden, prediction)
    W1 -= learning_rate * dw1
    W2 -= learning_rate * dw2

    if epoch % 1000 == 0 :
        _, prediction = forward(X)
        loss = calculate_loss(y, prediction)
        print(f"Epoch {epoch}, Loss : {loss :.6f}")

print("\nUpdated Weights and Biases:")

print("\nInput layer → Hidden layer")
print("Weights (W1):")
print(W1)

print("Biases (b1):")
print(b1)

print("\nHidden layer → Output layer")
print("Weights (W2):")
print(W2)

print("Biases (b2):")
print(b2)

_, prediction = forward(X)
predicted_classes = (prediction >=0.5 ).astype(int)
correct = 0 

for expected, predicted in zip(y, predicted_classes):
    expected_name = "Duck" if expected[0] == 1 else "chicken"
    predicted_name = "Duck" if predicted[0] == 1 else "chicken"
    result = (
        "Correct" if expected[0] == predicted[0] else "Incorrect"
    )
    if result == "Correct" :
        correct += 1 
    print(f"{expected_name:<12}{predicted_name:<12}{result}")
accuracy = correct / len(y) * 100 
print(f"\nFinal accuracy : {accuracy:.1f}%")