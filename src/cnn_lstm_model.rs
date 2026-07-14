use burn::{
    nn::{
        conv::{Conv2d, Conv2dConfig},
        lstm::{Lstm, LstmConfig},
        loss::CrossEntropyLossConfig,
        Linear, LinearConfig, Relu,
    },
    prelude::*,
};
use burn::train::{ClassificationOutput, TrainOutput, TrainStep, ValidStep};
use burn::tensor::backend::AutodiffBackend;
use crate::data::MnistBatch;

/// ## CNN-LSTM 하이브리드 분류기 모델 구조체
/// 
/// 2D 합성곱(CNN) 레이어로 이미지의 부분 공간 특징을 추출하고,
/// 이를 시퀀스(높이 28행) 데이터로 재배열하여 LSTM 레이어에 전달해 MNIST 이미지를 분류하는 모델입니다.
#[derive(Module, Debug)]
pub struct CnnLstmModel<B: Backend> {
    conv: Conv2d<B>,
    activation: Relu,
    lstm: Lstm<B>,
    linear: Linear<B>,
}

/// ## 모델 설정을 정의하는 구조체
#[derive(Config, Debug)]
pub struct CnnLstmModelConfig {
    #[config(default = 8)]
    pub channels: usize,       // CNN 출력 채널 수
    #[config(default = 128)]
    pub d_hidden: usize,       // LSTM Hidden state 차원
    #[config(default = 10)]
    pub num_classes: usize,    // 최종 분류 클래스 수 (MNIST는 10)
}

impl CnnLstmModelConfig {
    /// ## 모델 초기화 함수
    pub fn init<B: Backend>(&self, device: &B::Device) -> CnnLstmModel<B> {
        CnnLstmModel {
            // conv: 입력 채널 1(흑백) -> 출력 채널 channels, 커널 크기 3x3, 패딩 Same
            conv: Conv2dConfig::new([1, self.channels], [3, 3])
                .with_padding(burn::nn::PaddingConfig2d::Same)
                .init(device),
            activation: Relu::new(),
            // lstm: 시퀀스 입력 크기는 channels * 28 (각 시간 단계는 한 행의 28픽셀 * 채널 수)
            lstm: LstmConfig::new(self.channels * 28, self.d_hidden, true).init(device),
            linear: LinearConfig::new(self.d_hidden, self.num_classes).init(device),
        }
    }
}

impl<B: Backend> CnnLstmModel<B> {
    /// ## 순방향 연산 (Forward Pass)
    pub fn forward(&self, images: Tensor<B, 4>) -> Tensor<B, 2> {
        // 1. CNN 공간적 특징 추출
        // 입력: [BatchSize, 1, 28, 28]
        // 출력: [BatchSize, channels, 28, 28]
        let x = self.conv.forward(images);
        let x = self.activation.forward(x);
        
        // 2. LSTM 처리를 위한 시퀀스 재정렬
        // [BatchSize, channels, 28, 28] -> [BatchSize, 28, channels, 28] (높이 28을 시퀀스 길이로 사용)
        let x = x.swap_dims(1, 2);
        // [BatchSize, 28, channels, 28] -> [BatchSize, 28, channels * 28] (채널과 너비 차원을 평탄화)
        let x = x.flatten::<3>(2, 3);
        
        // 3. LSTM 순방향 연산 수행. 
        // 입력: [BatchSize, SeqLen=28, InputSize = channels * 28]
        // 출력: (output_tensor, final_state)
        // final_state.hidden: [BatchSize, d_hidden]
        let (_output, state) = self.lstm.forward(x, None);
        
        // 4. 최종 전결합 레이어를 통한 Logits 계산
        let logits = self.linear.forward(state.hidden);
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
impl<B: AutodiffBackend> TrainStep<MnistBatch<B>, ClassificationOutput<B>> for CnnLstmModel<B> {
    fn step(&self, batch: MnistBatch<B>) -> TrainOutput<ClassificationOutput<B>> {
        let item = self.forward_classification(batch.images, batch.targets);
        let grads = item.loss.backward();
        TrainOutput::new(self, grads, item)
    }
}

/// ## 검증 단계 (Validation Step) 구현
impl<B: Backend> ValidStep<MnistBatch<B>, ClassificationOutput<B>> for CnnLstmModel<B> {
    fn step(&self, batch: MnistBatch<B>) -> ClassificationOutput<B> {
        self.forward_classification(batch.images, batch.targets)
    }
}
