# CNN-LSTM 하이브리드 상세 기술 문서 및 성능 분석

이 문서는 MNIST 손글씨 이미지 분류를 위한 CNN-LSTM 하이브리드 모델의 구조와 연산 흐름을 설명하고, 실험적 성능 지표(CNN > LSTM > CNN-LSTM)의 발생 원인을 공학적 관점에서 심층 분석합니다.

---

## 1. 아키텍처 및 데이터 흐름

CNN-LSTM 모델은 합성곱(Convolutional) 연산을 통해 부분 공간적 특징을 추출한 후, 이를 시퀀스 형태로 시간적 순차 모델(LSTM)에 주입하는 하이브리드 네트워크입니다.

### 1) 차원 재배열 및 텐서 변환 수식
1.  **입력 텐서**: $X_{in} \in \mathbb{R}^{B \times 1 \times 28 \times 28}$
2.  **합성곱 연산 및 활성화**:
    $$X_{conv} = \text{ReLU}(\text{Conv2d}(X_{in})) \in \mathbb{R}^{B \times C \times 28 \times 28}$$
    *   $C$: 출력 채널 수 (기본값: 8)
3.  **차원 맞교환 (Permute/Swap)**: 높이(Height)를 시퀀스 축($T$)으로 사용하기 위해 축 1(채널)과 축 2(높이)를 전환합니다.
    $$X_{swap} = \text{swap\_dims}(X_{conv}, 1, 2) \in \mathbb{R}^{B \times 28 \times C \times 28}$$
4.  **평탄화 (Flatten)**: 각 시점(28개 단계)마다 채널 방향과 너비 방향의 정보(28픽셀)를 일차원 벡터로 병합합니다.
    $$X_{flat} = \text{flatten}(X_{swap}, 2, 3) \in \mathbb{R}^{B \times 28 \times (C \cdot 28)}$$
    *   LSTM의 입력 특징 크기(Input Size): $C \cdot 28 = 8 \cdot 28 = 224$ 차원.
5.  **LSTM 연산**:
    $$(H, (h_T, c_T)) = \text{LSTM}(X_{flat}, \text{None})$$
    *   $h_T \in \mathbb{R}^{B \times d_{hidden}}$: 최종 시점 $T=28$에서의 은닉 상태 벡터.
6.  **선형 분류기 매핑**:
    $$\text{Logits} = W_{out} h_T + b_{out} \in \mathbb{R}^{B \times 10}$$

---

## 2. 아키텍처 흐름도 (Mermaid)

```mermaid
graph TD
    Input["입력 이미지 [Batch, 1, 28, 28]"]
    
    subgraph CNN_Feature["1. 공간 특징 추출 (CNN)"]
        Conv["Conv2d (1 -> 8, Kernel=3x3, Padding=Same)"]
        ReLU["ReLU Activation"]
    end
    
    subgraph Reshape_Block["2. 시퀀스 변환 (Reshape & Flatten)"]
        Swap["Swap Dims (1 <-> 2) -> [Batch, 28, 8, 28]"]
        Flat["Flatten (dims 2,3) -> [Batch, 28, 224]"]
    end
    
    subgraph LSTM_Sequence["3. 시간 특징 추출 (LSTM)"]
        LSTM["LSTM Cell Loop (Input=224, Hidden=128)"]
        Hidden["최종 은닉 상태 h_28 [Batch, 128]"]
    end
    
    subgraph Classifier["4. 최종 분류"]
        FC["Linear Layer (128 -> 10)"]
    end
    
    Output["출력 Logits [Batch, 10]"]

    Input --> Conv
    Conv --> ReLU
    ReLU --> Swap
    Swap --> Flat
    Flat --> LSTM
    LSTM --> Hidden
    Hidden --> FC
    FC --> Output
```

---

## 3. 성능 비교 분석 (CNN > LSTM > CNN-LSTM)

실험 결과 모델별 성능이 **CNN > LSTM > CNN-LSTM** 순서로 도출되는 공학적 원인은 다음과 같습니다.

### 1) CNN이 가장 우수한 성능을 내는 이유
1.  **공간적 귀납 편향 (Spatial Inductive Bias)**: 
    이미지는 인접한 픽셀끼리 강한 상관관계를 가집니다. CNN은 **지역 수용 영역(Locality)**과 **이동 가중치 공유(Translation Invariance)**를 설계 단계부터 강제하므로, 2D 공간의 위상과 문맥(Strokes, Loops 등)을 극히 적은 파라미터로 명확하게 학습합니다.
2.  **전방향 2D 연산 경로**: 
    CNN은 가로 방향과 세로 방향의 정보를 대칭적이고 유연하게 축소(Pooling)해가며 처리하므로 정보 소실이 매우 적습니다.

### 2) LSTM이 CNN보다 성능이 낮은 이유
1.  **2D 위상 정보의 유실**: 
    LSTM은 이미지를 28행의 시퀀스로 분해합니다. 매 스텝 하나의 행($1 \times 28$)을 처리하므로, 가로 방향의 관계는 하나의 벡터 내에서 선형 결합되지만 **세로 방향의 상관관계는 오직 은닉 상태($h_t$)의 기억력에만 의존**해야 합니다. 
2.  **시간 축 이동 변이성(Temporal Shift Variance) 취약**:
    글씨가 위아래로 약간만 치우쳐도(Vertical Shift), LSTM 관점에서는 특정 패턴이 나타나는 시점(Time Step $t$)이 달라집니다. LSTM은 시간 흐름에 따른 변이에 완벽히 유연하지 않으므로 변형된 손글씨 처리에 취약합니다.
3.  **순차 연산 병목**:
    역전파 시 그래디언트가 28단계의 타임스텝을 연속해서 통과하므로 오차 역전파 정보가 희석될 확률이 CNN에 비해 큽니다.

### 3) CNN-LSTM이 상대적으로 성능이 가장 안 나오는 이유 (공학적 원인)

#### (1) 차원의 저주 (Curse of Dimensionality)와 파라미터 폭발
기존 LSTM 모델은 입력 특징 크기가 $28$이었으나, CNN-LSTM 모델은 합성곱 필터를 거친 채널 정보가 가미되어 입력 차원이 $C \cdot 28 = 8 \cdot 28 = 224$로 **8배** 급증합니다.
*   LSTM 가중치 크기는 입력 차원에 비례합니다. 입력 차원이 28에서 224로 늘어나면서 LSTM 게이트 내부 가중치 파라미터가 크게 증가하여, 간단한 MNIST 데이터셋 규모(60,000장)에서는 학습이 수렴하기 어렵고 **과적합(Overfitting) 발생 가능성**이 높습니다.

#### (2) 무너진 국소 수용 영역 (Receptive Field Broken)
CNN-LSTM은 매우 얕은 1개 층의 Conv2d 레이어($3 \times 3$ 커널)를 사용합니다. 
*   이로 인해 깊은 레이어 특징(High-level Semantic Features)을 얻지 못하고 국소적인 엣지(Edge) 신호만 대량으로 나열된 피처 맵을 얻게 됩니다.
*   이를 성급하게 `swap_dims`로 분할하여 LSTM에 공급하면, LSTM은 고차원의 물리적인 엣지 노이즈를 강하게 입력받아 패턴 추출 난이도가 오히려 증가합니다.

#### (3) 그래디언트 역전파 경로의 복잡화
합성곱 레이어 가중치를 업데이트하기 위한 그래디언트(Gradient)는 다음 경로를 통과해야 합니다.
$$\text{Loss} \rightarrow \text{Linear} \rightarrow \text{LSTM (28 steps)} \rightarrow \text{Flatten} \rightarrow \text{SwapDims} \rightarrow \text{Conv2d}$$
*   역전파 오차가 긴 LSTM 루프(28단계)를 먼저 역방향 통과한 뒤 합성곱 레이어에 도달해야 하므로, 합성곱 레이어의 초반 공간 필터 가중치가 제대로 학습되지 않고 무작위(Random) 상태에 가깝게 머물러 정보 병목을 일으킬 가능성이 매우 큽니다.
