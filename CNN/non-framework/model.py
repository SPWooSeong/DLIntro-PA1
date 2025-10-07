import numpy as np

def get_im2col_indices(x_shape, field_height, field_width, padding=0, stride=1):
    N, C, H, W = x_shape
    out_height = int((H + 2 * padding - field_height) / stride + 1)
    out_width = int((W + 2 * padding - field_width) / stride + 1)

    i0 = np.repeat(np.arange(field_height), field_width)
    i0 = np.tile(i0, C)
    i1 = stride * np.repeat(np.arange(out_height), out_width)

    j0 = np.tile(np.arange(field_width), field_height * C)
    j1 = stride * np.tile(np.arange(out_width), out_height)
    
    i = i0.reshape(-1, 1) + i1.reshape(1, -1)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)
    k = np.repeat(np.arange(C), field_height * field_width).reshape(-1, 1)

    return (k.astype(int), i.astype(int), j.astype(int))


def im2col_indices(x, field_height, field_width, padding=0, stride=1):
    p = padding
    x_padded = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode='constant')

    k, i, j = get_im2col_indices(x.shape, field_height, field_width, padding, stride)
    
    cols = x_padded[:, k, i, j]
    C = x.shape[1]
    cols = cols.transpose(1, 2, 0).reshape(field_height * field_width * C, -1)
    
    return cols


def col2im_indices(cols, x_shape, field_height, field_width, padding=0, stride=1):
    N, C, H, W = x_shape
    H_padded, W_padded = H + 2 * padding, W + 2 * padding
    x_padded = np.zeros((N, C, H_padded, W_padded), dtype=cols.dtype)

    k, i, j = get_im2col_indices(x_shape, field_height, field_width, padding, stride)

    cols_reshaped = cols.reshape(C * field_height * field_width, -1, N)
    cols_reshaped = cols_reshaped.transpose(2, 0, 1)
    np.add.at(x_padded, (slice(None), k, i, j), cols_reshaped)

    if padding == 0:
        return x_padded
    
    return x_padded[:, :, padding:-padding, padding:-padding]


class ConvLayer:
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        scale = np.sqrt(2 / (in_channels * kernel_size * kernel_size))
        self.weights = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * scale
        self.biases = np.zeros(out_channels)

    def forward(self, x):
        self.x_shape = x.shape
        N, C, H, W = x.shape
        self.x = x

        out_height = int((H + 2 * self.padding - self.kernel_size) / self.stride + 1)
        out_width = int((W + 2 * self.padding - self.kernel_size) / self.stride + 1)
        
        x_cols = im2col_indices(x, self.kernel_size, self.kernel_size, padding=self.padding, stride=self.stride)
        W_col = self.weights.reshape(self.out_channels, -1)
        out = W_col @ x_cols + self.biases.reshape(-1, 1)
        out = out.reshape(self.out_channels, out_height, out_width, N)
        out = out.transpose(3, 0, 1, 2)
        
        self.x_cols = x_cols
    
        return out

    def backward(self, dout, learning_rate):
        dout_reshaped = dout.transpose(1, 2, 3, 0).reshape(self.out_channels, -1)
        
        dW = dout_reshaped @ self.x_cols.T
        dW = dW.reshape(self.weights.shape)
        db = dout_reshaped.sum(axis=1)

        W_col = self.weights.reshape(self.out_channels, -1)
        dx_cols = W_col.T @ dout_reshaped
        dx = col2im_indices(dx_cols, self.x_shape, self.kernel_size, self.kernel_size, padding=self.padding, stride=self.stride)
        
        self.weights -= learning_rate * dW
        self.biases -= learning_rate * db

        return dx


class ReLULayer:
    def forward(self, x):
        self.mask = (x > 0)
    
        return x * self.mask

    def backward(self, dout):
    
        return dout * self.mask


class MaxPoolLayer:
    def __init__(self, size=2, stride=2):
        self.pool_height = size
        self.pool_width = size
        self.stride = stride
        self.padding = 0

    def forward(self, x):
        N, C, H, W = x.shape
        self.x = x

        out_height = int((H - self.pool_height) / self.stride + 1)
        out_width = int((W - self.pool_width) / self.stride + 1)
        x_reshaped = x.reshape(N * C, 1, H, W)
        self.x_cols = im2col_indices(x_reshaped, self.pool_height, self.pool_width, padding=self.padding, stride=self.stride)

        self.max_idx = np.argmax(self.x_cols, axis=0)
        out = self.x_cols[self.max_idx, np.arange(self.max_idx.size)]
        out = out.reshape(out_height, out_width, N, C).transpose(2, 3, 0, 1)
        
        return out

    def backward(self, dout):
        dout_flat = dout.transpose(2, 3, 0, 1).ravel()
        dx_cols = np.zeros_like(self.x_cols)
        dx_cols[self.max_idx, np.arange(self.max_idx.size)] = dout_flat
        dx = col2im_indices(dx_cols, (self.x.shape[0] * self.x.shape[1], 1, self.x.shape[2], self.x.shape[3]), self.pool_height, self.pool_width, padding=self.padding, stride=self.stride)
        dx = dx.reshape(self.x.shape)
        
        return dx


class FlattenLayer:
    def forward(self, x):
        self.x_shape = x.shape
    
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
    
        return dout.reshape(self.x_shape)


class FullyConnectedLayer:
    def __init__(self, input_size, output_size):
        scale = np.sqrt(2 / input_size)
        self.weights = np.random.randn(input_size, output_size) * scale
        self.biases = np.zeros(output_size)

    def forward(self, x):
        self.x = x
        out = x @ self.weights + self.biases
    
        return out

    def backward(self, dout, learning_rate):
        dW = self.x.T @ dout
        db = np.sum(dout, axis=0)
    
        dx = dout @ self.weights.T

        self.weights -= learning_rate * dW
        self.biases -= learning_rate * db
        
        return dx


class SoftmaxLayer:
    def forward(self, x):
        e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        self.out = e_x / np.sum(e_x, axis=1, keepdims=True)
    
        return self.out

    def backward(self, dout):
    
        return dout


class CrossEntropyLoss:
    def forward(self, input, target):
        N = input.shape[0]
        self.input = input
        self.target = target
        
        log_likelihood = -np.log(input[np.arange(N), target] + 1e-15)
        loss = np.sum(log_likelihood) / N
        
        return loss

    def backward(self):
        N = self.input.shape[0]
        dx = self.input.copy()
        dx[np.arange(N), self.target] -= 1
        dx /= N
        
        return dx
    

class ConvolutionalNeuralNetwork:
    def __init__(self):
        self.conv1 = ConvLayer(in_channels=1, out_channels=8, kernel_size=3, padding=1)
        self.relu1 = ReLULayer()
        self.pool1 = MaxPoolLayer(size=2, stride=2)
        self.conv2 = ConvLayer(in_channels=8, out_channels=16, kernel_size=3, padding=1)
        self.relu2 = ReLULayer()
        self.pool2 = MaxPoolLayer(size=2, stride=2)
        self.flatten = FlattenLayer()
        self.fc = FullyConnectedLayer(16 * 7 * 7, 10)
        self.softmax = SoftmaxLayer()
        self.layers = [self.conv1, self.relu1, self.pool1, self.conv2, self.relu2, self.pool2, self.flatten, self.fc, self.softmax]

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, d_output, learning_rate):
        # Iterate through layers in reverse for backpropagation
        for layer in reversed(self.layers):
            # Only pass learning_rate to layers that have weights to update
            if isinstance(layer, (ConvLayer, FullyConnectedLayer)):
                d_output = layer.backward(d_output, learning_rate)
            else:
                d_output = layer.backward(d_output)
        return d_output