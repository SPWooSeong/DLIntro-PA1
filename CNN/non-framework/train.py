import numpy as np
import pickle

from matplotlib import pyplot as plt

from dataloader import load_mnist_images, load_mnist_labels, DataLoader
from model import ConvolutionalNeuralNetwork, CrossEntropyLoss


def evaluate(model, data_loader, loss_function):
    total_loss = 0
    num_samples = 0
    
    for images, labels in data_loader:
        y_pred = model.forward(images)
        
        loss = loss_function.forward(y_pred, labels)
        total_loss += loss * images.shape[0]
        num_samples += images.shape[0]
        
    avg_loss = total_loss / num_samples

    return avg_loss


def train(model, train_loader, val_loader, loss_function, epochs, learning_rate, save_path):
    train_losses = []
    val_losses = []
    min_val_loss = 100
    
    for epoch in range(epochs):
        epoch_loss = 0
        correct_predictions = 0
        num_samples = 0

        for images, labels in train_loader:
            outputs = model.forward(images)
            loss = loss_function.forward(outputs, labels)
            epoch_loss += loss * images.shape[0]
            num_samples += images.shape[0]
    
            predictions = np.argmax(outputs, axis=1)
            correct_predictions += np.sum(predictions == labels)

            d_outputs = loss_function.backward()
            model.backward(d_outputs, learning_rate)

        avg_train_loss = epoch_loss / num_samples
        train_accuracy = correct_predictions / num_samples
        
        avg_val_loss = evaluate(model, val_loader, loss_function)
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)

        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_train_loss:.4f} | Accuracy: {train_accuracy:.4f}")

        if avg_val_loss < min_val_loss:
            min_val_epoch = epoch + 1
            min_val_loss = avg_val_loss
            with open(save_path, 'wb') as f:
                pickle.dump(model, f)


    print(f"\nselected model: epoch-{min_val_epoch}, validation loss-{min_val_loss:.4f}")

    plt.figure(figsize=(8, 5))
    
    plt.plot(range(1, epochs + 1), train_losses, 'b-', label='Training Loss')
    plt.plot(range(1, epochs + 1), val_losses, 'r-', label='Validation Loss')
    plt.title('Loss over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('./CNN/non-framework/results/loss_graph.png')

if __name__ == "__main__":
    train_images_path = './dataset/train-images-idx3-ubyte.gz'
    train_labels_path = './dataset/train-labels-idx1-ubyte.gz'
    val_images_path = './dataset/t10k-images-idx3-ubyte.gz'
    val_labels_path = './dataset/t10k-labels-idx1-ubyte.gz'
    save_path = './CNN/non-framework/results/cnn-non-framework.pkl'

    epochs = 50
    batch_size = 64
    learning_rate = 0.01

    print("Loading data...")
    train_images = load_mnist_images(train_images_path).reshape(-1, 1, 28, 28)
    train_labels = load_mnist_labels(train_labels_path)
    val_images = load_mnist_images(val_images_path).reshape(-1, 1, 28, 28)
    val_labels = load_mnist_labels(val_labels_path)
    print("Data loaded successfully.")

    train_images = train_images / 255.0
    val_images = val_images / 255.0

    model = ConvolutionalNeuralNetwork()
    train_loader = DataLoader(train_images, train_labels, batch_size, shuffle=True)
    val_loader = DataLoader(val_images, val_labels, batch_size, shuffle=False)
    loss_function = CrossEntropyLoss()
    
    train(model, train_loader, val_loader, loss_function, epochs, learning_rate, save_path)