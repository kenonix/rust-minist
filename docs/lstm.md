# LSTM (Long Short-Term Memory) 상세 기술 문서

이 문서는 MNIST 손글씨 이미지 분류를 위한 LSTM(Long Short-Term Memory) 모델의 수학적 기초, 아키텍처 흐름, 그리고 공학적 특징을 설명합니다.

---

## 1. 수학적 기초 및 연산 원리

LSTM은 순환 신경망(RNN) 내부 구조에 장기 메모리 역할을 하는 **셀 상태(Cell State)**와 단기 메모리 역할을 하는 **은닉 상태(Hidden State)**를 별도로 유지하고, 정보의 흐름을 정교하게 제어하는 3개의 게이트(Forget, Input, Output)를 도입해 장단기 의존성 문제를 극대화하여 해결합니다.

입력 시퀀스 $X \in \mathbb{R}^{T \times d_{input}}$ (MNIST: $T=28, d_{input}=28$)에 대하여 시점 $t$에서의 연산은 다음과 같습니다.

### 1) 망각 게이트 (Forget Gate)
이전 시점의 셀 상태 $c_{t-1}$의 정보 중 어떤 내용을 버릴지 결정합니다.

$$f_t = \sigma(W_f x_t + U_f h_{t-1} + b_f)$$

### 2) 입력 게이트 (Input Gate)
현재 입력 $x_t$와 은닉 상태 $h_{t-1}$로부터 얻은 정보 중 어떤 새로운 내용을 셀 상태에 저장할지 조절합니다.

$$i_t = \sigma(W_i x_t + U_i h_{t-1} + b_i)$$
$$\tilde{c}_t = \tanh(W_c x_t + U_c h_{t-1} + b_c)$$

*   $\tilde{c}_t$: 현재 시점에 추가될 가능성이 있는 후보 셀 상태

### 3) 셀 상태 업데이트 (Cell State Update)
이전 셀 상태 $c_{t-1}$에 망각 게이트를 적용하고, 현재 후보 셀 상태 $\tilde{c}_t$에 입력 게이트를 곱해 합산합니다. 이 덧셈 연산 경로가 오차가 역전파될 때 그래디언트 소실을 방지하는 고속도로(Highway) 역할을 합니다.

$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$

### 4) 출력 게이트 및 은닉 상태 결정 (Output Gate & Hidden State)
현재 셀 상태 $c_t$의 정제된 값을 바탕으로, 최종 외부 출력이자 다음 시점으로 흘러갈 은닉 상태 $h_t$를 생성합니다.

$$o_t = \sigma(W_o x_t + U_o h_{t-1} + b_o)$$
$$h_t = o_t \odot \tanh(c_t)$$

---

## 2. 아키텍처 흐름도 (Mermaid)

```mermaid
graph TD
    Input["입력 이미지 [Batch, 1, 28, 28]"]
    Squeeze["Squeeze Channel [Batch, 28, 28] (Sequence Length=28, Input Size=28)"]
    
    subgraph LSTM_Cell["LSTM Cell Loop (t = 1 to 28)"]
        direction TB
        Xt["입력 xt"]
        Ht_prev["이전 상태 ht-1"]
        Ct_prev["이전 셀 상태 ct-1"]
        
        ForgetGate["망각 게이트 f_t = σ(W_f*x_t + U_f*h_t-1)"]
        InputGate["입력 게이트 i_t = σ(W_i*x_t + U_i*h_t-1)"]
        CandCell["후보 셀 상태 c_tilde = tanh(W_c*x_t + U_c*h_t-1)"]
        
        NewCell["새 셀 상태 c_t = f_t ⊙ c_t-1 + i_t ⊙ c_tilde"]
        
        OutputGate["출력 게이트 o_t = σ(W_o*x_t + U_o*h_t-1)"]
        NewHidden["새 은닉 상태 h_t = o_t ⊙ tanh(c_t)"]
        
        Xt & Ht_prev --> ForgetGate & InputGate & CandCell & OutputGate
        ForgetGate & InputGate & CandCell & Ct_prev --> NewCell
        NewCell --> NewHidden
    end

    subgraph Classifier["분류기"]
        FinalState["최종 은닉 상태 h_28 [Batch, 128]"]
        FC["Linear Classifier (128 -> 10)"]
    end
    
    Output["출력 Logits [Batch, 10]"]

    Input --> Squeeze
    Squeeze --> Xt
    NewHidden -->|t=28| FinalState
    FinalState --> FC
    FC --> Output
```

---

## 3. 공학적 특징 및 장단점

### 장점
1.  **장기 의존성 강인성**: 셀 상태를 거치는 덧셈 기반의 그래디언트 전달 통로 덕분에 긴 시퀀스 문맥의 특징을 매우 강건하게 학습합니다.
2.  **안정성**: 수많은 자연어 처리 및 오디오 시퀀스 학습에서 성능 검증이 두텁게 입증된 강력한 아키텍처입니다.

### 단점
1.  **연산 복잡도**: 셀 당 총 4개의 게이트/후보 연산 레이어가 할당되므로 GRU나 RNN 대비 더 많은 행렬 연산이 요구되고 가중치가 큽니다.
2.  **메모리 오버헤드**: $c_t$와 $h_t$ 두 개의 상태 벡터를 매 스텝 계속 관리해야 하므로 긴 배치 연산 시 메모리 점유율이 높습니다.
