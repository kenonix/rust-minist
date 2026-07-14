# RNN - GRU (Gated Recurrent Unit) 상세 기술 문서

이 문서는 MNIST 손글씨 이미지 분류를 위한 GRU(Gated Recurrent Unit) 기반 RNN 모델의 수학적 기초, 아키텍처 흐름, 그리고 공학적 특징을 설명합니다.

---

## 1. 수학적 기초 및 연산 원리

vanilla RNN은 역전파 시 시간 단계를 거치며 그래디언트가 기하급수적으로 감소하거나 증가하는 **기울기 소실/폭주(Vanishing/Exploding Gradient)** 문제가 있습니다. 이를 보완하기 위해 게이팅 구조를 차용한 GRU를 활용합니다.

입력 시퀀스 $X = (x_1, x_2, \dots, x_T) \in \mathbb{R}^{T \times d_{input}}$ (MNIST의 경우 $T=28$, $d_{input}=28$)와 이전 시점의 hidden state $h_{t-1} \in \mathbb{R}^{d_{hidden}}$에 대하여 시점 $t$에서의 연산은 다음과 같이 정의됩니다.

### 1) 업데이트 게이트 (Update Gate)
이전 시점의 정보를 현재 시점까지 얼마나 유지할지를 결정합니다.

$$z_t = \sigma(W_z x_t + U_z h_{t-1} + b_z)$$

*   $\sigma(x) = \frac{1}{1 + e^{-x}}$: 출력값을 $[0, 1]$ 범위로 압축하는 시그모이드 함수
*   $W_z, U_z$: 학습 가능한 가중치 행렬, $b_z$: 편향 벡터

### 2) 리셋 게이트 (Reset Gate)
이전 시점의 hidden state 정보를 얼마나 망각할(reset)지 결정합니다.

$$r_t = \sigma(W_r x_t + U_r h_{t-1} + b_r)$$

### 3) 후보 은닉 상태 (Candidate Hidden State)
현재 입력과 리셋 게이트가 적용된 이전 hidden state를 활용하여 현재 시점의 새로운 정보를 나타내는 후보군을 만듭니다.

$$\tilde{h}_t = \tanh(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h)$$

*   $\odot$: 아다마르 곱 (Hadamard product, 요소별 곱셈)
*   $\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$: 출력 범위를 $[-1, 1]$로 조정하는 쌍곡탄젠트 함수

### 4) 은닉 상태 업데이트 (Hidden State Update)
최종 은닉 상태 $h_t$는 업데이트 게이트 $z_t$의 결과에 따라 이전 은닉 상태와 현재 후보 상태를 선형적으로 결합하여 구성됩니다.

$$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$

---

## 2. 아키텍처 흐름도 (Mermaid)

```mermaid
graph TD
    Input["입력 이미지 [Batch, 1, 28, 28]"]
    Squeeze["Squeeze Channel [Batch, 28, 28] (Sequence Length=28, Input Size=28)"]
    
    subgraph GRU_Cell["GRU Cell Loop (t = 1 to 28)"]
        direction TB
        Xt["입력 xt (t번째 행)"]
        Ht_prev["이전 상태 ht-1"]
        
        UpdateGate["업데이트 게이트 z_t = σ(W_z*x_t + U_z*h_t-1)"]
        ResetGate["리셋 게이트 r_t = σ(W_r*x_t + U_r*h_t-1)"]
        
        CandState["후보 상태 h_tilde = tanh(W_h*x_t + U_h*(r_t ⊙ h_t-1))"]
        
        NewState["최종 상태 h_t = (1 - z_t) ⊙ h_t-1 + z_t ⊙ h_tilde"]
        
        Xt & Ht_prev --> UpdateGate
        Xt & Ht_prev --> ResetGate
        ResetGate --> CandState
        Xt --> CandState
        UpdateGate & CandState & Ht_prev --> NewState
    end

    subgraph OutputBlock["출력 및 분류기"]
        Slice["최종 시점 은닉 상태 h_28 [Batch, 128] 추출"]
        FC["Linear Classifier (128 -> 10)"]
    end
    
    Output["출력 Logits [Batch, 10]"]

    Input --> Squeeze
    Squeeze --> Xt
    NewState -->|t=28| Slice
    Slice --> FC
    FC --> Output
```

---

## 3. 공학적 특징 및 장단점

### 장점
1.  **파라미터 절약**: LSTM과 비교하여 셀 상태(Cell State)가 없고 게이트가 2개(Update, Reset)뿐이므로 계산 속도가 빠르고 파라미터가 적습니다.
2.  **그래디언트 보존**: 게이트 시스템 덕분에 vanilla RNN 대비 긴 시퀀스에서도 그래디언트를 효과적으로 보존합니다.

### 단점
1.  **병렬 연산의 한계**: 재귀(Recurrent) 구조 특성상 시점 $t$의 연산이 완료되려면 반드시 $t-1$ 시점의 결과가 계산 완료되어야 하므로 GPU의 가속 병렬 처리를 100% 활용하기 어렵습니다.
2.  **단방향성**: 기본 GRU는 단방향으로만 정보가 흐르므로 시퀀스의 뒷부분 정보가 앞부분에 직접적인 영향을 주지 못합니다.
