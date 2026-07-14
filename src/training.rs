use crate::data::{MnistBatch, MnistBatcher};
use crate::model::Model;
use crate::model::ModelConfig;
use burn::data::dataloader::DataLoaderBuilder;
use burn::data::dataset::vision::MnistDataset;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::AdamConfig;
use burn::prelude::*;
use burn::record::CompactRecorder;
use burn::tensor::backend::AutodiffBackend;
use burn::train::metric::{AccuracyMetric, LossMetric};
use burn::train::{ClassificationOutput, LearnerBuilder, TrainOutput, TrainStep, ValidStep};


/// ## 학습 단계 (Train Step) 구현
/// 
/// 학습 데이터 배치(`MnistBatch`)를 받아 순방향 연산을 수행하고, 
/// 손실 값에 대한 역전파 그래디언트를 계산하여 반환합니다.
/// 
/// ### 수학적 역전파 및 경사도 계산 수식
/// 손실 함수 $\mathcal{L}$에 대해 가중치 매개변수 $W$의 그래디언트는 연쇄 법칙(Chain Rule)에 의해 다음과 같이 계산됩니다:
/// $$\frac{\partial \mathcal{L}}{\partial W} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial W}$$
/// - $\hat{y}$: 소프트맥스 확률
/// - $z$: 모델이 출력한 Logits
/// - `item.loss.backward()`가 호출되면 연산 그래프를 역추적하여 각 가중치의 경사도를 계산합니다.
impl<B: AutodiffBackend> TrainStep<MnistBatch<B>, ClassificationOutput<B>> for Model<B> {
    fn step(&self, batch: MnistBatch<B>) -> TrainOutput<ClassificationOutput<B>> {
        // 1. 순방향 연산 및 손실(Loss) 계산 수행
        let item = self.forward_classification(batch.images, batch.targets);
        
        // 2. 역전파를 통해 기울기(Gradients) 계산
        let grads = item.loss.backward();
        
        // 3. 현재 가중치 상태(self), 계산된 기울기(grads), 그리고 출력값(item)을 묶어서 반환
        TrainOutput::new(self, grads, item)
    }
}

/// ## 검증 단계 (Validation Step) 구현
/// 
/// 검증 데이터 배치를 받아 예측값 및 손실 값만 계산하며, 가중치 업데이트를 위한 그래디언트는 계산하지 않습니다.
impl<B: Backend> ValidStep<MnistBatch<B>, ClassificationOutput<B>> for Model<B> {
    fn step(&self, batch: MnistBatch<B>) -> ClassificationOutput<B> {
        // 순방향 연산 및 손실 계산만 수행 (그래디언트 계산 비활성)
        self.forward_classification(batch.images, batch.targets)
    }
}

impl<B: Backend> Model<B> {
    /// ## 분류 전용 순방향 및 손실 계산 함수
    /// 
    /// 이미지를 모델에 통과시켜 로짓을 얻고, 정답 레이블과의 교차 엔트로피 손실을 계산하여 반환합니다.
    /// 
    /// ### 다중 클래스 교차 엔트로피 손실 함수 (Cross Entropy Loss) 수식
    /// 정답 클래스가 $c \in \{0, \dots, C-1\}$이고, 모델의 로짓 출력이 $z \in \mathbb{R}^{C}$일 때,
    /// 소프트맥스(Softmax)를 통한 정답 클래스의 확률 분포 $\hat{y}_c$와 손실 $L$은 다음과 같이 정의됩니다:
    /// $$\hat{y}_c = \text{Softmax}(z)_c = \frac{e^{z_c}}{\sum_{j=0}^{C-1} e^{z_j}}$$
    /// $$L(z, c) = -\log \hat{y}_c = -z_c + \log \left( \sum_{j=0}^{C-1} e^{z_j} \right)$$
    /// 
    /// 전체 미니배치 $B$개에 대한 평균 손실 $\mathcal{L}$은 다음과 같습니다:
    /// $$\mathcal{L} = \frac{1}{B} \sum_{b=1}^{B} L(z^{(b)}, c^{(b)})$$
    pub fn forward_classification(
        &self,
        images: Tensor<B, 4>,
        targets: Tensor<B, 1, Int>,
    ) -> ClassificationOutput<B> {
        // 1. 모델 순방향 전파: 로짓 계산 -> [BatchSize, 10]
        let output = self.forward(images);
        
        // 2. 크로스 엔트로피 손실 함수 계산
        let loss = CrossEntropyLossConfig::new()
            .init(&output.device())
            .forward(output.clone(), targets.clone());

        // 3. 결과를 ClassificationOutput 구조체에 바인딩
        ClassificationOutput::new(loss, output, targets)
    }
}

/// ## 전체 학습 설정 구조체
#[derive(Config)]
pub struct TrainingConfig {
    pub model: ModelConfig,        // 모델 구조 설정
    pub optimizer: AdamConfig,    // Adam 옵티마이저 설정
    #[config(default = 15)]
    pub num_epochs: usize,        // 학습 에포크 횟수
    #[config(default = 64)]
    pub batch_size: usize,        // 배치 크기
    #[config(default = 4)]
    pub num_workers: usize,       // 데이터 로더 작업자(스레드) 수
    #[config(default = 42)]
    pub seed: u64,                // 무작위 시드값
    #[config(default = 1e-4)]
    pub lr: f64,                  // 학습률 (Learning Rate)
}

/// ## MNIST CNN 학습 실행 함수
/// 
/// 데이터셋 준비, 데이터로더 구성, 옵티마이저 최적화 설정 및 학습 루프를 구동합니다.
/// 
/// ### Adam Optimizer(아담 최적화) 수식 설명
/// 학습률 $\eta$, 모멘텀 계수 $\beta_1, \beta_2$, 수치 안정성 상수 $\epsilon$에 대하여 가중치 $W$의 스텝 업데이트 식은 다음과 같습니다:
/// 1. 그래디언트: $g_t = \nabla_W \mathcal{L}_t$
/// 2. 1차 모멘트(평균): $m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$
/// 3. 2차 모멘트(분산): $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$
/// 4. 편향 수정(Bias Correction): 
///    $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
/// 5. 파라미터 업데이트: 
///    $$W_{t+1} = W_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$
pub fn train<B: AutodiffBackend>(artifact_dir: &str, config: TrainingConfig, device: B::Device) {
    // 1. 아티팩트(체크포인트/로그) 저장 디렉토리 생성
    std::fs::create_dir_all(artifact_dir).ok();
    
    // 현재 설정을 JSON 파일로 백업
    config
        .save(format!("{}/config.json", artifact_dir))
        .expect("학습 설정을 저장하지 못했습니다.");

    // 2. 데이터 배처(Batcher) 설정
    // 학습용 배처: 자동 미분을 지원하는 백엔드 B 사용
    let batcher_train = MnistBatcher::<B>::new(device.clone());
    // 검증용 배처: 기울기 계산이 필요 없으므로 B의 내부 백엔드(InnerBackend) 사용
    let batcher_valid = MnistBatcher::<B::InnerBackend>::new(device.clone());

    // 3. 데이터 로더(DataLoader) 구축
    let dataloader_train = DataLoaderBuilder::new(batcher_train)
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(MnistDataset::train());

    let dataloader_valid = DataLoaderBuilder::new(batcher_valid)
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(MnistDataset::test());

    // 4. Learner 구축 및 학습 시작
    // 학습 과정 중 메트릭(정확도, 손실)을 기록 및 터미널 차트 시각화(plot)하도록 빌드합니다.
    let learner = LearnerBuilder::new(artifact_dir)
        .metric_train_numeric(AccuracyMetric::new())
        .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(CompactRecorder::new())
        .devices(vec![device.clone()])
        .num_epochs(config.num_epochs)
        .build(
            config.model.init::<B>(&device), // 모델 가중치 초기화
            config.optimizer.init(),         // Adam 옵티마이저 초기화
            config.lr,                       // 학습률
        );

    // 학습 구동 시작
    let _model_trained = learner.fit(dataloader_train, dataloader_valid);
}
