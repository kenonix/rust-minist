use burn::{
    nn::{
        gru::{Gru, GruConfig},
        loss::CrossEntropyLossConfig,
        Linear, LinearConfig,
    },
    prelude::*,
};
use burn::train::{ClassificationOutput, TrainOutput, TrainStep, ValidStep};
use burn::tensor::backend::AutodiffBackend;
use crate::data::MnistBatch;

/// ## RNN 분류기 모델 구조체
/// 
/// MNIST 손글씨 이미지를 28x28 시퀀스로 해석하여 순차적으로 분류하는 GRU 기반 RNN 모델입니다.
/// 시퀀스 길이: 28 (이미지의 행 개수)
/// 입력 크기: 28 (각 행의 픽셀 열 개수)
#[derive(Module, Debug)]
pub struct RnnModel<B: Backend> {
    rnn: Gru<B>,
    linear: Linear<B>,
}

/// ## 모델 설정을 정의하는 구조체
#[derive(Config, Debug)]
pub struct RnnModelConfig {
    #[config(default = 28)]
    pub d_input: usize,        // 입력 차원 (행당 픽셀 수 = 28)
    #[config(default = 128)]
    pub d_hidden: usize,       // Hidden state 차원
    #[config(default = 10)]
    pub num_classes: usize,    // 최종 분류 클래스 수 (MNIST는 10)
}

impl RnnModelConfig {
    /// ## 모델 초기화 함수
    pub fn init<B: Backend>(&self, device: &B::Device) -> RnnModel<B> {
        RnnModel {
            rnn: GruConfig::new(self.d_input, self.d_hidden, true).init(device),
            linear: LinearConfig::new(self.d_hidden, self.num_classes).init(device),
        }
    }
}

impl<B: Backend> RnnModel<B> {
    /// ## 순방향 연산 (Forward Pass)
    pub fn forward(&self, images: Tensor<B, 4>) -> Tensor<B, 2> {
        // [BatchSize, 1, 28, 28] -> [BatchSize, 28, 28] (Squeeze channel dimension)
        let x = images.squeeze::<3>(1);
        
        // GRU 순방향 연산 수행. 
        // 입력: [BatchSize, SeqLen=28, InputSize=28]
        // 출력: [BatchSize, SeqLen=28, HiddenSize=128]
        let output = self.rnn.forward(x, None);
        
        // 마지막 시점(seq_len = 28)의 Hidden State 추출
        // shape: [BatchSize, 1, HiddenSize=128] -> [BatchSize, HiddenSize=128]
        let dims = output.dims();
        let final_hidden = output.slice([0..dims[0], 27..28, 0..dims[2]]).squeeze::<2>(1);
        
        // 마지막 시점의 Hidden State를 선형 레이어에 매핑하여 Logits 생성
        let logits = self.linear.forward(final_hidden);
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
impl<B: AutodiffBackend> TrainStep<MnistBatch<B>, ClassificationOutput<B>> for RnnModel<B> {
    fn step(&self, batch: MnistBatch<B>) -> TrainOutput<ClassificationOutput<B>> {
        let item = self.forward_classification(batch.images, batch.targets);
        let grads = item.loss.backward();
        TrainOutput::new(self, grads, item)
    }
}

/// ## 검증 단계 (Validation Step) 구현
impl<B: Backend> ValidStep<MnistBatch<B>, ClassificationOutput<B>> for RnnModel<B> {
    fn step(&self, batch: MnistBatch<B>) -> ClassificationOutput<B> {
        self.forward_classification(batch.images, batch.targets)
    }
}
