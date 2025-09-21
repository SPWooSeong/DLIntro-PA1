import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from model import PyTorchNeuralNetwork
from dataloader import load_mnist_images, load_mnist_labels

def train(model, train_loader, epochs, learning_rate, save_path='trained_model.pkl'):
    # 손실 함수와 옵티마이저 정의
    # PyTorch의 CrossEntropyLoss는 SoftMax를 내부적으로 포함합니다.
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    
    # GPU 사용 가능 여부 확인
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    for epoch in range(epochs):
        model.train() # 모델을 훈련 모드로 설정
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        
        for images, labels in train_loader:
            # 데이터를 GPU로 이동
            images, labels = images.to(device), labels.to(device)
            
            # 옵티마이저의 기울기 초기화
            optimizer.zero_grad()
            
            # 순전파 (Forward pass)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # 역전파 및 가중치 업데이트 (Backward pass and optimization)
            loss.backward()
            optimizer.step()
            
            # 통계 업데이트
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            correct_predictions += (predicted == labels).sum().item()
            total_samples += labels.size(0)
            
        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = correct_predictions / total_samples
        
        print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_accuracy:.4f}")

    # 훈련된 모델의 state_dict를 저장
    torch.save(model.state_dict(), save_path)
    print(f"\n모델이 {save_path}에 저장되었습니다.")


if __name__ == '__main__':
    train_images_path = '../../dataset/train-images-idx3-ubyte.gz'
    train_labels_path = '../../dataset/train-labels-idx1-ubyte.gz'

    print("훈련 데이터를 로딩 중...")
    # dataloader.py의 함수를 사용하여 numpy 배열로 데이터 로드
    train_images_np = load_mnist_images(train_images_path)
    train_labels_np = load_mnist_labels(train_labels_path)

    # 데이터를 PyTorch Tensor로 변환
    # 이미지 정규화: 0-255 -> 0.0-1.0
    train_images_tensor = torch.from_numpy(train_images_np.copy()).float() / 255.0
    train_labels_tensor = torch.from_numpy(train_labels_np.copy()).long()
    
    # TensorDataset과 DataLoader 생성
    train_dataset = TensorDataset(train_images_tensor, train_labels_tensor)
    
    batch_size = 64
    epochs = 10
    learning_rate = 0.01

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    print("데이터 로딩 완료.")

    # 모델 인스턴스 생성
    input_size = 28 * 28
    hidden_size1 = 128
    hidden_size2 = 64
    output_size = 10
    model = PyTorchNeuralNetwork(input_size, hidden_size1, hidden_size2, output_size)

    print("\n훈련 시작...")
    train(model, train_loader, epochs, learning_rate, save_path='trained_pytorch_model.pt')
    print("\n훈련 완료.")