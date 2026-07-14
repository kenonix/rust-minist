# CNN (Convolutional Neural Network) 상세 기술 문서

이 문서는 MNIST 손글씨 이미지 분류를 위한 CNN 모델의 수학적 기초, 아키텍처 흐름, 그리고 공학적 특징을 설명합니다.

---

## 1. 수학적 기초 및 연산 원리

합성곱 신경망(CNN)은 2차원 공간적 구조(Spatial Structure)를 가진 이미지 데이터의 지역적 특징(Local Features)을 효과적으로 추출하기 위한 구조입니다.

### 1) 2D 합성곱 연산 (2D Convolution)
입력 텐서 $X \in \mathbb{R}^{C_{in} \times H \times W}$와 학습 가능한 필터(커널) $K \in \mathbb{R}^{C_{out} \times C_{in} \times K_h \times K_w}$ 사이의 연산은 다음과 같이 정의됩니다. 출력 텐서의 특정 채널 $c_{out}$과 좌표 $(i, j)$에서의 값 $Y_{c_{out}}(i, j)$는 다음과 같습니다.

$$Y_{c_{out}}(i, j) = b_{c_{out}} + \sum_{c_{in}=0}^{C_{in}-1} \sum_{m=0}^{K_h-1} \sum_{n=0}^{K_w-1} X_{c_{in}}(i \cdot s_h + m, j \cdot s_w + n) \cdot K_{c_{out}, c_{in}}(m, n)$$

*   $b_{c_{out}}$: 출력 채널별 편향(Bias)
*   $s_h, s_w$: 높이 및 너비 방향의 스트라이드(Stride)
*   프로젝트 구현 사양: $K_h = K_w = 3$, $s_h = s_w = 1$, Padding = `Same` (입력 해상도 유지)

### 2) 활성화 함수: ReLU (Rectified Linear Unit)
합성곱 연산은 선형 결합이므로, 신경망에 비선형성(Non-linearity)을 부여하기 위해 ReLU 활성화 함수를 적용합니다.

$$f(x) = \max(0, x)$$

ReLU는 $x > 0$ 영역에서 그래디언트가 $1$로 일정하게 유지되므로, 역전파 과정에서 기울기 소실(Vanishing Gradient) 문제를 완화합니다.

### 3) 풀링 연산: Adaptive Average Pooling 2D
출력 피처 맵의 크기를 고정된 크기($H_{out} \times W_{out}$)로 다운샘플링합니다. 대상 격자 영역의 신호 강도 평균을 계산합니다.

$$Y_{c}(i, j) = \frac{1}{|R_{i,j}|} \sum_{(m, n) \in R_{i,j}} X_{c}(m, n)$$

*   $R_{i,j}$: 출력 좌표 $(i, j)$에 대응되는 입력 텐서의 수용 영역(Receptive Field)
*   프로젝트 구현 사양: 출력 크기를 $[8, 8]$로 고정하여 입력 이미지 크기의 변화에 강건한 고정 차원 벡터 추출.

---

## 2. 아키텍처 흐름도 (Mermaid)

```mermaid
graph TD
    Input["입력 이미지 [Batch, 1, 28, 28]"]
    
    subgraph Layer1["첫 번째 합성곱 블록"]
        Conv1["Conv2d (1 -> 32, Kernel=3x3, Padding=Same)"]
        ReLU1["ReLU Activation"]
    end
    
    subgraph Layer2["두 번째 합성곱 블록"]
        Conv2["Conv2d (32 -> 64, Kernel=3x3, Padding=Same)"]
        ReLU2["ReLU Activation"]
    end
    
    subgraph Downsampling["차원 축소 및 정규화"]
        Pool["Adaptive Avg Pool 2d (output=[8, 8])"]
        Flatten["Flatten (64 * 8 * 8 -> 4096)"]
        Dropout["Dropout (p=0.3)"]
    end
    
    subgraph Classifier["분류기 (Fully-Connected Layer)"]
        FC1["Linear (4096 -> 128)"]
        ReLU3["ReLU Activation"]
        FC2["Linear (128 -> 10)"]
    end
    
    Output["출력 Logits [Batch, 10]"]

    Input --> Conv1
    Conv1 --> ReLU1
    ReLU1 --> Conv2
    Conv2 --> ReLU2
    ReLU2 --> Pool
    Pool --> Flatten
    Flatten --> Dropout
    Dropout --> FC1
    FC1 --> ReLU3
    ReLU3 --> FC2
    FC2 --> Output
```

---

## 3. 공학적 특징 및 장단점

### 장점
1.  **공간적 불변성 (Spatial Invariance)**: 커널 가중치 공유(Weight Sharing) 및 풀링 연산을 통해 객체의 위치 변화에 무관하게 주요 기하학적 특징(선, 면, 경계선 등)을 효과적으로 포착합니다.
2.  **파라미터 효율성**: 완전 연결 신경망(Fully-Connected Network) 대비 학습해야 할 가중치 매개변수가 매우 적어 과적합(Overfitting) 위험이 상대적으로 적습니다.

### 단점
1.  **시점 및 위상 정보 유실**: 풀링 레이어를 거치며 특징의 대략적인 위치 정보만 남고 미세한 공간적 위상 관계 정보가 일부 손실될 수 있습니다.
2.  **비일차원적 수용 영역**: 커널 크기가 고정되어 있으므로 전역적인 문맥적(Contextual) 관계 정보를 단일 레이어 내에서 파악하기 어렵습니다.
