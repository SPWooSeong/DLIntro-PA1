import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from model import NeuralNetwork
from dataloader import load_mnist_images, load_mnist_labels, DataLoader


def evaluate(model, dataloader, mean, std):
    total_loss = 0
    num_images = 0
    model.eval()
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.astype(np.float32) / 255.0
            images = (images - mean) / (std + 1e-8)
            images = torch.from_numpy(images)
            labels = torch.from_numpy(labels).long()
            
            y_pred = model(images)
            
            loss = torch.nn.functional.cross_entropy(y_pred, labels)
            
            total_loss += loss * images.shape[0]
            num_images += images.shape[0]
            
    average_loss = total_loss / num_images
    
    return average_loss



def train(model, train_dataloader, val_dataloader, epochs, learning_rate, save_path):    
    full_train_images = train_dataloader.images
    full_train_images_normalized = full_train_images.astype(np.float32) / 255.0
    mean = np.mean(full_train_images_normalized)
    std = np.std(full_train_images_normalized)
    
    train_losses = []
    val_losses = []
    min_val_loss = 100

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)

    model.train()

    for epoch in range(epochs):
        epoch_loss = 0
        num_correct_predictions = 0
        num_images = 0
        
        for images, labels in train_dataloader:
            images = images.astype(np.float32) / 255.0
            images = (images - mean) / (std + 1e-8)
            
            images = torch.from_numpy(images)
            labels = torch.from_numpy(labels).long()
            optimizer.zero_grad()
          
            y_pred = model(images)
            
            loss = criterion(y_pred, labels)
            epoch_loss += loss.item() * images.shape[0]
            
            loss.backward()
            optimizer.step()
            
            _, predicted = torch.max(y_pred.data, 1)
            num_correct_predictions += (predicted == labels).sum().item()
            num_images += images.shape[0]
        
        average_train_loss = epoch_loss / num_images
        train_accuracy = num_correct_predictions / num_images

        average_val_loss = evaluate(model, val_dataloader, mean, std)

        train_losses.append(average_train_loss)
        val_losses.append(average_val_loss)

        print(f"Epoch {epoch+1}/{epochs}, Loss: {average_train_loss:.4f}, Accuracy: {train_accuracy:.4f}")

        if average_val_loss < min_val_loss:
            min_val_epoch = epoch + 1
            min_val_loss = average_val_loss
            torch.save(model, save_path)

    print(f"\nselected model: epoch-{min_val_epoch}, validation loss-{min_val_loss:.4f}")

    plt.figure(figsize=(8, 5))
    
    plt.plot(range(1, epochs + 1), train_losses, 'b-', label='Training Loss')
    plt.plot(range(1, epochs + 1), val_losses, 'r-', label='Validation Loss')
    plt.title('Loss over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('./NN/framework/results/loss_graph.png')


if __name__ == '__main__':
    train_images_path = './dataset/train-images-idx3-ubyte.gz'
    train_labels_path = './dataset/train-labels-idx1-ubyte.gz'
    val_images_path = './dataset/t10k-images-idx3-ubyte.gz'
    val_labels_path = './dataset/t10k-labels-idx1-ubyte.gz'
    save_path = './NN/framework/results/nn-framework.pt'
    
    print("Loading training data...")
    train_images = load_mnist_images(train_images_path)
    train_labels = load_mnist_labels(train_labels_path)
    val_images = load_mnist_images(val_images_path)
    val_labels = load_mnist_labels(val_labels_path)
    print("Data loaded successfully.")

    input_size = 28 * 28
    hidden_size1 = 128
    hidden_size2 = 64
    output_size = 10
    batch_size = 64
    epochs = 50
    learning_rate = 0.01

    model = NeuralNetwork(input_size, hidden_size1, hidden_size2, output_size)
    train_dataloader = DataLoader(train_images, train_labels, batch_size, shuffle=True)
    val_dataloader = DataLoader(val_images, val_labels, batch_size, shuffle=False)
    
    train(model, train_dataloader, val_dataloader, epochs, learning_rate, save_path)