use burn::{
    nn::{
        conv::{Conv2d, Conv2dConfig},
        pool::{AdaptiveAvgPool2d, AdaptiveAvgPool2dConfig},
        loss::CrossEntropyLossConfig,
        Dropout, DropoutConfig, Linear, LinearConfig, Relu,
    },
    prelude::*,
};
use burn::train::{ClassificationOutput, TrainOutput, TrainStep, ValidStep};
use burn::tensor::backend::AutodiffBackend;
use crate::data::MnistBatch;

/// ## CNN 분류기 모델 구조체
/// 
/// MNIST 손글씨 이미지(28x28)를 분류하기 위한 2층 합성곱 신경망(Convolutional Neural Network)입니다.
#[derive(Module, Debug)]
pub struct CnnModel<B: Backend> {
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
pub struct CnnModelConfig {
    #[config(default = 32)]
    pub channels1: usize,      // 첫 번째 Conv 레이어의 출력 채널 수
    #[config(default = 64)]
    pub channels2: usize,      // 두 번째 Conv 레이어의 출력 채널 수
    #[config(default = 10)]
    pub num_classes: usize,    // 최종 분류 클래스 수 (MNIST는 10)
    #[config(default = 0.3)]
    pub dropout: f64,          // 드롭아웃 확률
}

impl CnnModelConfig {
    /// ## 모델 초기화 함수
    /// 
    /// 설정을 기반으로 가중치를 생성하고 지정된 연산 장치(device)에 할당합니다.
    pub fn init<B: Backend>(&self, device: &B::Device) -> CnnModel<B> {
        CnnModel {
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

impl<B: Backend> CnnModel<B> {
    /// ## 순방향 연산 (Forward Pass)
    /// 
    /// 입력 이미지 텐서를 받아 각 레이어를 거쳐 예측값(Logits)을 산출합니다.
    pub fn forward(&self, images: Tensor<B, 4>) -> Tensor<B, 2> {
        let x = self.conv1.forward(images);
        let x = self.activation.forward(x);
        
        let x = self.conv2.forward(x);
        let x = self.activation.forward(x);
        
        let x = self.pool.forward(x);
        let x = x.flatten(1, 3);
        let x = self.dropout.forward(x);
        
        let x = self.linear1.forward(x);
        let x = self.activation.forward(x);
        
        let logits = self.linear2.forward(x);
        logits
    }

    /// ## 분류 전용 순방향 및 손실 계산 함수
    pub fn forward_classification(
        &self,
        images: Tensor<B, 4>,
        targets: Tensor<B, 1, Int>,
    ) -> ClassificationOutput<B> {
        let output = self.forward(images);
        let loss = CrossEntropyLossConfig::new()
            .init(&output.device())
            .forward(output.clone(), targets.clone());

        ClassificationOutput::new(loss, output, targets)
    }
}

/// ## 학습 단계 (Train Step) 구현
impl<B: AutodiffBackend> TrainStep<MnistBatch<B>, ClassificationOutput<B>> for CnnModel<B> {
    fn step(&self, batch: MnistBatch<B>) -> TrainOutput<ClassificationOutput<B>> {
        let item = self.forward_classification(batch.images, batch.targets);
        let grads = item.loss.backward();
        TrainOutput::new(self, grads, item)
    }
}

/// ## 검증 단계 (Validation Step) 구현
impl<B: Backend> ValidStep<MnistBatch<B>, ClassificationOutput<B>> for CnnModel<B> {
    fn step(&self, batch: MnistBatch<B>) -> ClassificationOutput<B> {
        self.forward_classification(batch.images, batch.targets)
    }
}
