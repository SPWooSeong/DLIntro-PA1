import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from matplotlib import pyplot as plt

from dataloader import load_mnist_images, load_mnist_labels
from model import ConvolutionalNeuralNetwork


def evaluate(model, device, data_loader, loss_function):
    model.eval()
    total_loss = 0
    num_samples = 0
    
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            
            y_pred = model(images)
            
            loss = loss_function(y_pred, labels)
            total_loss += loss.item() * images.size(0)
            num_samples += images.size(0)
            
    avg_loss = total_loss / num_samples
    return avg_loss


def train(model, device, train_loader, val_loader, loss_function, optimizer, epochs, save_path):
    train_losses = []
    val_losses = []
    min_val_loss = 100
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        correct_predictions = 0
        num_samples = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_function(outputs, labels)
            
            loss.backward()
            optimizer.step()
    
            epoch_loss += loss.item() * images.size(0)
            num_samples += images.size(0)
            _, predictions = torch.max(outputs.data, 1)
            correct_predictions += (predictions == labels).sum().item()

        avg_train_loss = epoch_loss / num_samples
        train_accuracy = correct_predictions / num_samples
        
        avg_val_loss = evaluate(model, device, val_loader, loss_function)
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)

        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_train_loss:.4f} | Accuracy: {train_accuracy:.4f} | Val Loss: {avg_val_loss:.4f}")

        if avg_val_loss < min_val_loss:
            min_val_epoch = epoch + 1
            min_val_loss = avg_val_loss
            torch.save(model, save_path)

    print(f"\nselected model: epoch-{min_val_epoch}, validation loss-{min_val_loss:.4f}")

    plt.figure(figsize=(8, 5))
    
    plt.plot(range(1, epochs + 1), train_losses, 'b-', label='Training Loss')
    plt.plot(range(1, epochs + 1), val_losses, 'r-', label='Validation Loss')
    plt.title('Loss over Epochs (PyTorch Framework)')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig('./CNN/framework/results/loss_graph.png')


if __name__ == "__main__":
    train_images_path = './dataset/train-images-idx3-ubyte.gz'
    train_labels_path = './dataset/train-labels-idx1-ubyte.gz'
    val_images_path = './dataset/t10k-images-idx3-ubyte.gz'
    val_labels_path = './dataset/t10k-labels-idx1-ubyte.gz'
    save_path = './CNN/framework/results/cnn-framework.pt'

    epochs = 50
    batch_size = 64
    learning_rate = 0.001

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("Loading data...")
    train_images_np = load_mnist_images(train_images_path).reshape(-1, 1, 28, 28)
    train_labels_np = load_mnist_labels(train_labels_path)
    val_images_np = load_mnist_images(val_images_path).reshape(-1, 1, 28, 28)
    val_labels_np = load_mnist_labels(val_labels_path)
    print("Data loaded successfully.")

    train_images_np = train_images_np / 255.0
    val_images_np = val_images_np / 255.0

    train_images = torch.from_numpy(train_images_np.copy()).float()
    train_labels = torch.from_numpy(train_labels_np.copy()).long()
    val_images = torch.from_numpy(val_images_np.copy()).float()
    val_labels = torch.from_numpy(val_labels_np.copy()).long()

    train_dataset = TensorDataset(train_images, train_labels)
    val_dataset = TensorDataset(val_images, val_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = ConvolutionalNeuralNetwork().to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    train(model, device, train_loader, val_loader, loss_function, optimizer, epochs, save_path)