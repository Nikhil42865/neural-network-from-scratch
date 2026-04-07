import numpy as np

class Dense:
    def __init__(self, input_size, output_size):
        self.weights = np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        self.bias = np.zeros((1, output_size))

    def forward(self, x):
        self.input = x
        self.output = np.dot(x, self.weights) + self.bias
        return self.output

    def backward(self, d_output, learning_rate):
        dW = np.dot(self.input.T, d_output)
        db = np.sum(d_output, axis=0, keepdims=True)

        d_input = np.dot(d_output, self.weights.T)

        # update
        self.weights -= learning_rate * dW
        self.bias -= learning_rate * db

        return d_input