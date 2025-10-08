## 1-(1). NN-non-framework
학습 과정
학습 결과인 check point는 './NN/non-framework/results/nn-non-framework.pkl'로 저장됨
학습 과정에서 비교되는 train loss/validation loss의 비교 결과는 './NN/non-framework/results/loss_graph.png'로 저장됨
```
python NN/non-framework/train.py
```

추론 과정
test set으로 진행한 정확도, confusion matrix, Top-3 Image가 결과로써 나옴
confusion matrix는 './NN/non-framework/results/confusion_matrix.txt'로 저장됨
Top-3 Image는 './NN/non-framework/results/top3_images.png'로 저장됨
```
python NN/non-framework/infer.py
```

## 1-(2). NN-framework
학습 과정
학습 결과인 check point는 './NN/framework/results/nn-framework.pt'로 저장됨
학습 과정에서 비교되는 train loss/validation loss의 비교 결과는 './NN/framework/results/loss_graph.png'로 저장됨
```
python NN/framework/train.py
```

추론 과정
test set으로 진행한 정확도, confusion matrix, Top-3 Image가 결과로써 나옴
confusion matrix는 './NN/framework/results/confusion_matrix.txt'로 저장됨
Top-3 Image는 './NN/framework/results/top3_images.png'로 저장됨
```
python NN/framework/infer.py
```

## 2-(1). CNN-non-framework
학습 과정
학습 결과인 check point는 './CNN/non-framework/results/cnn-non-framework.pkl'로 저장됨
학습 과정에서 비교되는 train loss/validation loss의 비교 결과는 './CNN/non-framework/results/loss_graph.png'로 저장됨
```
python CNN/non-framework/train.py
```

추론 과정
test set으로 진행한 정확도, confusion matrix, Top-3 Image가 결과로써 나옴
confusion matrix는 './CNN/non-framework/results/confusion_matrix.txt'로 저장됨
Top-3 Image는 './CNN/non-framework/results/top3_images.png'로 저장됨
```
python CNN/non-framework/infer.py
```
## 2-(2). CNN-framework
학습 과정
학습 결과인 check point는 './CNN/framework/results/cnn-framework.pt'로 저장됨
학습 과정에서 비교되는 train loss/validation loss의 비교 결과는 './CNN/framework/results/loss_graph.png'로 저장됨
```
python CNN/framework/train.py
```

추론 과정
test set으로 진행한 정확도, confusion matrix, Top-3 Image가 결과로써 나옴
confusion matrix는 './CNN/framework/results/confusion_matrix.txt'로 저장됨
Top-3 Image는 './CNN/framework/results/top3_images.png'로 저장됨
```
python CNN/framework/infer.py
```

## 폴더 구조
PA1/
│
├── CNN/
│   ├── framework/
│   │   ├── results/
│   │   └── codes
│   └── non-framework/
│       ├── results/
│       └── codes
│
├── NN/
│   ├── framework/
│   │   ├── results/
│   │   └── codes
│   └── non-framework/
│       ├── results/
│       └── codes
│
├── dataset/
├── .gitignore
└── README.md

