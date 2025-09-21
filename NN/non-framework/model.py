import numpy as np


class Linear:
    def __init__(self, input_size, output_size):
        self.weights = np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        self.biases = np.zeros(output_size)
        self.input_data = None
    
    
    def forward(self, x):
        self.input_data = x

        return np.dot(x, self.weights) + self.biases
    

    def backward(self, d_output):
        self.d_weights = np.dot(self.input_data.T, d_output)
        self.d_biases = np.sum(d_output, axis=0)
        d_input = np.dot(d_output, self.weights.T)
        
        return d_input


class ReLU:
    def __init__(self):
        self.input_data = None


    def forward(self, x):
        self.input_data = x

        return np.maximum(0, x)


    def backward(self, d_output):
        d_input = d_output.copy()
        d_input[self.input_data <= 0] = 0

        return d_input


def calculate_softmax(x):
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / np.sum(e_x, axis=-1, keepdims=True)


def calculate_CEloss(y_pred, y_true):
    epsilon = 1e-12    
    loss = -np.sum(y_true * np.log(y_pred + epsilon)) / y_pred.shape[0]

    return loss


def differentiate_CEloss(y_pred, y_true):
    return (y_pred - y_true) / y_pred.shape[0]


class NeuralNetwork:
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size):
        self.linear1 = Linear(input_size, hidden_size1)
        self.relu1 = ReLU()
        self.linear2 = Linear(hidden_size1, hidden_size2)
        self.relu2 = ReLU()
        self.linear3 = Linear(hidden_size2, output_size)
        self.layers = [self.linear1, self.relu1, self.linear2, self.relu2, self.linear3]


    def forward(self, x):
        x = x.reshape(x.shape[0], -1)
        x = self.linear1.forward(x)
        x = self.relu1.forward(x)
        x = self.linear2.forward(x)
        x = self.relu2.forward(x)
        x = self.linear3.forward(x)
        result = calculate_softmax(x)
        
        return result


    def backward(self, d_output):
        d_input = self.linear3.backward(d_output)
        d_input = self.relu2.backward(d_input)
        d_input = self.linear2.backward(d_input)
        d_input = self.relu1.backward(d_input)
        d_input = self.linear1.backward(d_input)
