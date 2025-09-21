import torch
import torch.nn as nn

class PyTorchNeuralNetwork(nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size):
        super(PyTorchNeuralNetwork, self).__init__()
        # 첫 번째 Linear-ReLU 레이어
        self.layer1 = nn.Sequential(
            nn.Linear(input_size, hidden_size1),
            nn.ReLU()
        )
        # 두 번째 Linear-ReLU 레이어
        self.layer2 = nn.Sequential(
            nn.Linear(hidden_size1, hidden_size2),
            nn.ReLU()
        )
        # 마지막 Linear 레이어
        self.layer3 = nn.Linear(hidden_size2, output_size)
    
    def forward(self, x):
        # 입력 데이터를 2D 텐서로 평탄화 (flatten)
        # 28x28 이미지를 784 크기의 벡터로 변환
        x = x.view(x.size(0), -1)
        
        # 순전파 연산
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        
        return x

# 예시 사용법 (Optional)
if __name__ == '__main__':
    # 모델 파라미터 정의
    input_size = 28 * 28
    hidden_size1 = 128
    hidden_size2 = 64
    output_size = 10
    batch_size = 32

    # 모델 인스턴스 생성
    model = PyTorchNeuralNetwork(input_size, hidden_size1, hidden_size2, output_size)
    print(model)

    # 더미 입력 데이터 생성 (28x28 이미지 32개)
    dummy_input = torch.randn(batch_size, 28, 28)
    
    # 순전파 실행
    output = model(dummy_input)
    print(f"\nOutput shape: {output.shape}")