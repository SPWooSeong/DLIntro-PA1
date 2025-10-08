import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from dataloader import load_mnist_images, load_mnist_labels, DataLoader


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


def save_confusion_matrix(loaded_model, data_loader, mean, std, save_path):
    all_predictions = []
    all_labels = []

    loaded_model.eval()
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.astype(np.float32) / 255.0
            images = (images - mean) / (std + 1e-8)
            images_tensor = torch.from_numpy(images)

            y_pred = loaded_model(images_tensor)
            
            predicted_classes = torch.argmax(y_pred, dim=1).numpy()
            
            all_predictions.extend(predicted_classes)
            all_labels.extend(labels)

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


def save_top3_images(loaded_model, data_loader, mean, std, save_path):
    print("\n--- Top-3 Image Predictions ---")
    
    top3_images_per_class = {i: [] for i in range(10)}
    top3_probs_per_class = {i: [] for i in range(10)}

    loaded_model.eval()
    with torch.no_grad():
        for i in range(len(data_loader.images)):
            image = data_loader.images[i]
            true_label = data_loader.labels[i]

            preprocessed_image = image.astype(np.float32) / 255.0
            preprocessed_image = (preprocessed_image - mean) / (std + 1e-8)
            preprocessed_image_tensor = torch.from_numpy(preprocessed_image).reshape(1, 28, 28)
            
            y_pred_single = loaded_model(preprocessed_image_tensor)
            y_probs_single = F.softmax(y_pred_single, dim=1).squeeze().numpy()
            
            predicted_class = np.argmax(y_probs_single)

            if predicted_class == true_label:
                correct_prob = y_probs_single[true_label]
                
                if len(top3_images_per_class[true_label]) < 3:
                    top3_images_per_class[true_label].append(image)
                    top3_probs_per_class[true_label].append(correct_prob)
                else:
                    min_prob = min(top3_probs_per_class[true_label])
                    if correct_prob > min_prob:
                        min_prob_index = top3_probs_per_class[true_label].index(min_prob)
                        top3_images_per_class[true_label][min_prob_index] = image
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
                
                ax.imshow(image.reshape(28, 28), cmap='gray')
                ax.set_title(f"{prob*100:.1f}%")
                ax.axis('off')
            else:
                ax.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path)
    print(f"top3 images with probabilities for each class saved to {save_path}")

if __name__ == '__main__':
    model_path = './NN/framework/results/nn-framework.pt'
    test_images_path = './dataset/t10k-images-idx3-ubyte.gz'
    test_labels_path = './dataset/t10k-labels-idx1-ubyte.gz'
    confusion_matrix_path = './NN/framework/results/confusion_matrix.txt'
    top3_images_with_probs_path = './NN/framework/results/top3_images.png'


    test_images = load_mnist_images(test_images_path)
    test_labels = load_mnist_labels(test_labels_path)

    batch_size = 64
    data_loader = DataLoader(test_images, test_labels, batch_size, shuffle=False)

    loaded_model = torch.load(model_path, weights_only=False)
    
    full_images = data_loader.images
    full_images_normalized = full_images.astype(np.float32) / 255.0
    mean = np.mean(full_images_normalized)
    std = np.std(full_images_normalized)
    
    save_confusion_matrix(loaded_model, data_loader, mean, std, confusion_matrix_path)
    save_top3_images(loaded_model, data_loader, mean, std, top3_images_with_probs_path)