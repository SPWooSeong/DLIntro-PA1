import numpy as np
import pickle
import time
from dataloader import load_mnist_images, load_mnist_labels, DataLoader
from model import ConvolutionalNeuralNetwork, ConvLayer, FullyConnectedLayer, CrossEntropyLoss

# The one_hot_encode function is removed as it's not compatible with the provided CrossEntropyLoss.

def evaluate(model, data_loader, loss_function):
    """Evaluates the model's performance on a given dataset."""
    total_loss = 0
    num_samples = 0
    
    for images, labels in data_loader:
        # Forward pass
        outputs = model.forward(images)
        
        # Calculate loss
        loss = loss_function.forward(outputs, labels)
        total_loss += loss * images.shape[0]
        num_samples += images.shape[0]
        
    avg_loss = total_loss / num_samples
    return avg_loss

def train(model, train_loader, val_loader, loss_function, epochs, learning_rate, save_path):
    """Trains the neural network."""
    min_val_loss = float('inf')
    
    for epoch in range(epochs):
        train_loss = 0
        num_samples = 0
        
        # --- Training Phase ---
        for batch_idx, (images, labels) in enumerate(train_loader):
            # Forward pass
            outputs = model.forward(images)
            loss = loss_function.forward(outputs, labels)
            train_loss += loss * images.shape[0]
            num_samples += images.shape[0]
    
            # Backward pass
            d_outputs = loss_function.backward()
            model.backward(d_outputs, learning_rate)

        avg_train_loss = train_loss / num_samples
        
        # --- Validation Phase ---
        avg_val_loss = evaluate(model, val_loader, loss_function)
        
        temp = 9999
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_train_loss:.4f} | Accuracy: {temp:.4f}")

        # --- Save Best Model ---
        if avg_val_loss < min_val_loss:
            min_val_epoch = epoch + 1
            min_val_loss = avg_val_loss
            min_val_model = model


    print(f"\nselected model: epoch-{min_val_epoch}, validation loss-{min_val_loss:.4f}")

    with open(save_path, 'wb') as f:
        pickle.dump(min_val_model, f)
    print(f"\nModel saved to {save_path}")

if __name__ == "__main__":
    # --- Configuration ---
    train_images_path = './dataset/train-images-idx3-ubyte.gz'
    train_labels_path = './dataset/train-labels-idx1-ubyte.gz'
    val_images_path = './dataset/t10k-images-idx3-ubyte.gz'
    val_labels_path = './dataset/t10k-labels-idx1-ubyte.gz'
    save_path = './CNN/non-framework/results/cnn-non-framework.pkl'

    epochs = 10 
    batch_size = 64
    learning_rate = 0.01  # Adjusted for better stability

    # --- Data Loading and Preparation ---
    print("Loading data...")
    train_images = load_mnist_images(train_images_path).reshape(-1, 1, 28, 28)
    train_labels = load_mnist_labels(train_labels_path)
    val_images = load_mnist_images(val_images_path).reshape(-1, 1, 28, 28) # Added reshape
    val_labels = load_mnist_labels(val_labels_path)
    print("Data loaded successfully.")

    # Normalize images
    train_images = train_images / 255.0
    val_images = val_images / 255.0

    # --- Model and DataLoader Initialization ---
    model = ConvolutionalNeuralNetwork()
    train_loader = DataLoader(train_images, train_labels, batch_size, shuffle=True)
    val_loader = DataLoader(val_images, val_labels, batch_size, shuffle=False)
    loss_function = CrossEntropyLoss()
    
    # --- Start Training ---
    print("Starting training...")
    train(model, train_loader, val_loader, loss_function, epochs, learning_rate, save_path)
    print("Training finished.")