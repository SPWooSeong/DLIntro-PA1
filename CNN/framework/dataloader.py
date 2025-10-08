import numpy as np
import gzip


def load_mnist_images(file_path):
    with gzip.open(file_path, 'rb') as f:
        _ = int.from_bytes(f.read(4), 'big')
        num_images = int.from_bytes(f.read(4), 'big')
        rows = int.from_bytes(f.read(4), 'big')
        cols = int.from_bytes(f.read(4), 'big')
        
        images = np.frombuffer(f.read(), dtype=np.uint8)
        images = images.reshape(num_images, rows, cols)
        
    return images


def load_mnist_labels(file_path):
    with gzip.open(file_path, 'rb') as f:
        _ = int.from_bytes(f.read(4), 'big')
        num_labels = int.from_bytes(f.read(4), 'big')
        
        labels = np.frombuffer(f.read(), dtype=np.uint8)
        
    return labels


class DataLoader:
    def __init__(self, images, labels, batch_size, shuffle=True):
        self.images = images
        self.labels = labels
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_samples = len(images)
        self.current_index = 0
        self.indices = np.arange(self.num_samples)

    def __iter__(self):
        if self.shuffle:
            np.random.shuffle(self.indices)
        self.current_index = 0
        
        return self

    def __next__(self):
        if self.current_index >= self.num_samples:
            raise StopIteration
        
        end_index = min(self.current_index + self.batch_size, self.num_samples)
        batch_indices = self.indices[self.current_index:end_index]
        
        batch_images = self.images[batch_indices]
        batch_labels = self.labels[batch_indices]
        
        self.current_index = end_index
        
        return batch_images, batch_labels