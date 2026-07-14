use burn::{
    nn::{
        conv::{Conv2d, Conv2dConfig},
        pool::{AdaptiveAvgPool2d, AdaptiveAvgPool2dConfig},
        Dropout, DropoutConfig, Linear, LinearConfig, Relu,
    },
    prelude::*,
};

/// ## CNN 분류기 모델 구조체
/// 
/// MNIST 손글씨 이미지(28x28)를 분류하기 위한 2층 합성곱 신경망(Convolutional Neural Network)입니다.
#[derive(Module, Debug)]
pub struct Model<B: Backend> {
    conv1: Conv2d<B>,           // 첫 번째 합성곱 레이어
    conv2: Conv2d<B>,           // 두 번째 합성곱 레이어
    pool: AdaptiveAvgPool2d,     // 어댑티브 평균 풀링 레이어
    dropout: Dropout,           // 과적합 방지용 드롭아웃
    linear1: Linear<B>,         // 첫 번째 전결합(선형) 레이어
    linear2: Linear<B>,         // 최종 출력(분류) 레이어
    activation: Relu,           // ReLU 활성화 함수
}

/// ## 모델 구성을 정의하는 설정 구조체
#[derive(Config, Debug)]
pub struct ModelConfig {
    #[config(default = 32)]
    pub channels1: usize,      // 첫 번째 Conv 레이어의 출력 채널 수
    #[config(default = 64)]
    pub channels2: usize,      // 두 번째 Conv 레이어의 출력 채널 수
    #[config(default = 10)]
    pub num_classes: usize,    // 최종 분류 클래스 수 (MNIST는 10)
    #[config(default = 0.3)]
    pub dropout: f64,          // 드롭아웃 확률
}

impl ModelConfig {
    /// ## 모델 초기화 함수
    /// 
    /// 설정을 기반으로 가중치를 생성하고 지정된 연산 장치(device)에 할당합니다.
    pub fn init<B: Backend>(&self, device: &B::Device) -> Model<B> {
        Model {
            // conv1: 입력 채널 1(흑백) -> 출력 채널 channels1, 커널 크기 3x3, 패딩은 입력 크기를 유지하도록 Same 설정
            conv1: Conv2dConfig::new([1, self.channels1], [3, 3])
                .with_padding(burn::nn::PaddingConfig2d::Same)
                .init(device),
            // conv2: 입력 채널 channels1 -> 출력 채널 channels2, 커널 크기 3x3, 패딩 Same
            conv2: Conv2dConfig::new([self.channels1, self.channels2], [3, 3])
                .with_padding(burn::nn::PaddingConfig2d::Same)
                .init(device),
            // pool: 합성곱 레이어를 거친 임의 크기의 맵을 고정된 8x8 크기로 다운샘플링합니다.
            pool: AdaptiveAvgPool2dConfig::new([8, 8]).init(),
            // dropout: 학습 중에 무작위로 뉴런을 비활성화하여 모델 일반화 성능을 향상시킵니다.
            dropout: DropoutConfig::new(self.dropout).init(),
            // linear1: 풀링된 맵을 평탄화(Flatten)한 텐서 크기(channels2 * 8 * 8)를 입력으로 받아 128차원으로 선형 매핑합니다.
            linear1: LinearConfig::new(self.channels2 * 8 * 8, 128).init(device),
            // linear2: 128차원에서 클래스 개수(10)차원으로 변환하여 최종 Logits을 출력합니다.
            linear2: LinearConfig::new(128, self.num_classes).init(device),
            activation: Relu::new(),
        }
    }
}

impl<B: Backend> Model<B> {
    /// ## 순방향 연산 (Forward Pass)
    /// 
    /// 입력 이미지 텐서를 받아 각 레이어를 거쳐 예측값(Logits)을 산출합니다.
    /// 
    /// ### 입력/출력 텐서 크기 변화 (Shape Flow)
    /// 1. `images`: $[B, 1, 28, 28]$ (BatchSize, Channel, Height, Width)
    /// 2. `conv1`: $[B, 8, 28, 28]$
    /// 3. `conv2`: $[B, 16, 28, 28]$
    /// 4. `pool`: $[B, 16, 8, 8]$
    /// 5. `flatten`: $[B, 1024]$ ($1024 = 16 \times 8 \times 8$)
    /// 6. `linear1`: $[B, 128]$
    /// 7. `linear2`: $[B, 10]$
    /// 
    /// ### 각 레이어 기능별 수학적 수식 설명
    /// 
    /// 1. **2D 합성곱 연산 (`Conv2d`)**:
    ///    입력 이미지의 국소 영역에 공유 가중치 필터를 곱하여 특징 맵을 추출합니다.
    ///    $$Y(c_{out}, i, j) = b(c_{out}) + \sum_{c_{in}} \sum_{p=0}^{K_h-1} \sum_{q=0}^{K_w-1} X(c_{in}, i + p - p_h, j + q - p_w) \cdot W(c_{out}, c_{in}, p, q)$$
    ///    - $W$: 합성곱 필터 가중치, $b$: 편향
    ///    - $p_h, p_w$: 패딩 크기 (Same 패딩은 출력 해상도를 입력과 동일하게 만듭니다.)
    /// 
    /// 2. **정형 선형 유닛 활성화 (`ReLU`)**:
    ///    네트워크에 비선형 표현 능력을 부여하기 위해 양수 신호만 그대로 통과시키고 음수는 차단합니다.
    ///    $$f(x) = \max(0, x)$$
    /// 
    /// 3. **어댑티브 평균 풀링 (`AdaptiveAvgPool2d`)**:
    ///    특징 맵의 공간적 차원을 다운샘플링하여 계산량을 줄이고 병진 불변성(Translation Invariance)을 부여합니다.
    ///    출력 윈도우 크기에 맞게 격자 셀을 설정하고 해당 영역 내 값들의 평균을 구합니다.
    ///    $$Y(c, i, j) = \frac{1}{|S_{i, j}|} \sum_{(x, y) \in S_{i, j}} X(c, x, y)$$
    ///    - $S_{i,j}$는 $(i, j)$번째 출력 픽셀에 대응되는 입력 픽셀들의 인덱스 영역입니다.
    /// 
    /// 4. **드롭아웃 (`Dropout`)**:
    ///    학습 시 매 스텝마다 뉴런을 활성화 확률 $1-p$로 무작위 무효화(0으로 설정)하여 가중치 간의 공조 현상(Co-adaptation)을 깨뜨립니다.
    ///    $$y = \frac{1}{1-p} (x \odot m), \quad m_i \sim \text{Bernoulli}(1-p)$$
    ///    - $\odot$는 요소별 곱셈(Element-wise multiplication)입니다.
    /// 
    /// 5. **전결합 선형 레이어 (`Linear`)**:
    ///    특징 벡터들을 가중치 행렬과 편향 벡터를 통해 최종 예측 결과 차원으로 사영(Projection)합니다.
    ///    $$y = W x + b$$
    pub fn forward(&self, images: Tensor<B, 4>) -> Tensor<B, 2> {
        // [BatchSize, 1, 28, 28] -> [BatchSize, channels1, 28, 28]
        let x = self.conv1.forward(images);
        let x = self.activation.forward(x);
        
        // -> [BatchSize, channels2, 28, 28]
        let x = self.conv2.forward(x);
        let x = self.activation.forward(x);
        
        // -> [BatchSize, channels2, 8, 8]
        let x = self.pool.forward(x);
        
        // 평탄화(Flatten): 4차원 텐서 [B, C, H, W]의 1번 차원(C)부터 3번 차원(W)까지 1차원으로 병합하여 [B, C*H*W] 형태로 만듭니다.
        // [BatchSize, channels2, 8, 8] -> [BatchSize, channels2 * 8 * 8] (예: [BatchSize, 1024])
        let x = x.flatten(1, 3);
        
        // 과적합 방지
        let x = self.dropout.forward(x);
        
        // -> [BatchSize, 128]
        let x = self.linear1.forward(x);
        let x = self.activation.forward(x);
        
        // -> [BatchSize, 10] (최종 출력 Logits)
        let logits = self.linear2.forward(x);
        
        logits
    }
}
