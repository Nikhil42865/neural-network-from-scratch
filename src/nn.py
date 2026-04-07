from layers import Dense
from activations import relu, sigmoid, relu_derivative, sigmoid_derivative

class NeuralNetwork:
    def __init__(self):
        self.l1 = Dense(2, 8)
        self.l2 = Dense(8, 8)
        self.l3 = Dense(8, 1)

    def forward(self, x):
        self.z1 = self.l1.forward(x)
        self.a1 = relu(self.z1)

        self.z2 = self.l2.forward(self.a1)
        self.a2 = relu(self.z2)

        self.z3 = self.l3.forward(self.a2)
        self.a3 = sigmoid(self.z3)

        return self.a3

    def backward(self, y, learning_rate):
        dA3 = self.a3 - y
        dZ3 = dA3 * sigmoid_derivative(self.a3)

        dA2 = self.l3.backward(dZ3, learning_rate)
        dZ2 = dA2 * relu_derivative(self.z2)

        dA1 = self.l2.backward(dZ2, learning_rate)
        dZ1 = dA1 * relu_derivative(self.z1)

        _ = self.l1.backward(dZ1, learning_rate)