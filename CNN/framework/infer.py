import numpy as np
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, TensorDataset

from model import ConvolutionalNeuralNetwork
from dataloader import load_mnist_images, load_mnist_labels


def calculate_and_print_metrics(conf_matrix):
    total_correct = np.trace(conf_matrix)
    total_samples = np.sum(conf_matrix)
    accuracy = total_correct / total_samples

    print("\n--- Performance Metrics ---")
    print(f"Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("-" * 35)
    print(f"{'Class':>5} | {'Precision':>10} | {'Recall':>10}")
    print("-" * 35)

    num_classes = conf_matrix.shape[0]
    for i in range(num_classes):
        TP = conf_matrix[i, i]
        FP = np.sum(conf_matrix[:, i]) - TP
        FN = np.sum(conf_matrix[i, :]) - TP

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        
        print(f"{i:>5} | {precision:>10.4f} | {recall:>10.4f}")
    print("-" * 35)


def save_confusion_matrix(loaded_model, data_loader, save_path, device):
    loaded_model.eval()
    all_predictions = []
    all_labels = []
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            
            y_pred = loaded_model(images)
            _, predicted_classes = torch.max(y_pred.data, 1)
            
            all_predictions.extend(predicted_classes.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)

    num_classes = 10
    conf_matrix = np.zeros((num_classes, num_classes), dtype=int)
    for i in range(len(all_labels)):
        conf_matrix[all_labels[i], all_predictions[i]] += 1
    
    calculate_and_print_metrics(conf_matrix)

    print("\n--- Confusion Matrix ---")
    row_sums = conf_matrix.sum(axis=1, keepdims=True)
    normalized_conf_matrix = conf_matrix / row_sums

    np.set_printoptions(precision=2, suppress=True)
    print(normalized_conf_matrix)

    with open(save_path, 'w') as f:
        f.write("Confusion Matrix:\n")
        np.savetxt(f, normalized_conf_matrix, fmt='%.2f', delimiter='\t')
        print(f"confusion matrix saved to {save_path}")


def save_top3_images(loaded_model, test_images_tensor, test_labels_np, save_path, device):
    print("\n--- Top-3 Image Predictions ---")
    loaded_model.eval()
    
    top3_images_per_class = {i: [] for i in range(10)}
    top3_probs_per_class = {i: [] for i in range(10)}

    with torch.no_grad():
        for i in range(len(test_images_tensor)):
            image_tensor = test_images_tensor[i].unsqueeze(0).to(device)
            true_label = test_labels_np[i]

            y_pred_single = loaded_model(image_tensor)[0]
            
            probs = torch.nn.functional.softmax(y_pred_single, dim=0)
            
            predicted_prob, predicted_class_tensor = torch.max(probs, 0)
            predicted_class = predicted_class_tensor.item()

            if predicted_class == true_label:
                correct_prob = probs[true_label].item()
                original_image = (image_tensor.cpu().numpy().squeeze() * 255).astype(np.uint8)
                
                if len(top3_images_per_class[true_label]) < 3:
                    top3_images_per_class[true_label].append(original_image)
                    top3_probs_per_class[true_label].append(correct_prob)
                else:
                    min_prob_index = np.argmin(top3_probs_per_class[true_label])
                    if correct_prob > top3_probs_per_class[true_label][min_prob_index]:
                        top3_images_per_class[true_label][min_prob_index] = original_image
                        top3_probs_per_class[true_label][min_prob_index] = correct_prob

    fig, axes = plt.subplots(10, 4, figsize=(10, 20))
    fig.suptitle('Top 3 Confident Predictions for Each Class', fontsize=16)
    
    for i in range(10):
        sorted_indices = np.argsort(top3_probs_per_class[i])[::-1]
        
        axes[i, 0].text(0.5, 0.5, f"Class {i}", ha='center', va='center', fontsize=12)
        axes[i, 0].axis('off')
        
        for j in range(3):
            ax = axes[i, j + 1]
            if j < len(sorted_indices):
                img_idx = sorted_indices[j]
                image = top3_images_per_class[i][img_idx]
                prob = top3_probs_per_class[i][img_idx]
                
                ax.imshow(image, cmap='gray')
                ax.set_title(f"{prob*100:.1f}%")
                ax.axis('off')
            else:
                ax.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path)
    print(f"top3 images with probabilities for each class saved to {save_path}")


if __name__ == '__main__':
    model_path = './CNN/framework/results/cnn-framework.pt'
    test_images_path = './dataset/t10k-images-idx3-ubyte.gz'
    test_labels_path = './dataset/t10k-labels-idx1-ubyte.gz'
    confusion_matrix_path = './CNN/framework/results/confusion_matrix.txt'
    top3_images_with_probs_path = './CNN/framework/results/top3_images.png'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 64

    test_images_np = load_mnist_images(test_images_path)
    test_labels_np = load_mnist_labels(test_labels_path)
    
    test_images_tensor = torch.from_numpy(test_images_np.copy()).float().unsqueeze(1) / 255.0
    test_labels_tensor = torch.from_numpy(test_labels_np.copy()).long()
    
    test_dataset = TensorDataset(test_images_tensor, test_labels_tensor)
    data_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    loaded_model = ConvolutionalNeuralNetwork().to(device)
    loaded_model.load_state_dict(torch.load(model_path, map_location=device))

    save_confusion_matrix(loaded_model, data_loader, confusion_matrix_path, device)
    save_top3_images(loaded_model, test_images_tensor, test_labels_np, top3_images_with_probs_path, device)