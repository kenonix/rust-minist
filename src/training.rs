use crate::data::{MnistBatch, MnistBatcher};
use crate::cnn_model::{CnnModel, CnnModelConfig};
use crate::rnn_model::{RnnModel, RnnModelConfig};
use crate::lstm_model::{LstmModel, LstmModelConfig};
use crate::cnn_lstm_model::{CnnLstmModel, CnnLstmModelConfig};
use burn::data::dataloader::DataLoaderBuilder;
use burn::data::dataset::vision::MnistDataset;
use burn::optim::AdamConfig;
use burn::prelude::*;
use burn::record::CompactRecorder;
use burn::tensor::backend::AutodiffBackend;
use burn::train::metric::{AccuracyMetric, LossMetric};
use burn::train::LearnerBuilder;

/// ## CNN 학습 설정 구조체
#[derive(Config)]
pub struct CnnTrainingConfig {
    pub model: CnnModelConfig,        // CNN 모델 구조 설정
    pub optimizer: AdamConfig,      // Adam 옵티마이저 설정
    #[config(default = 15)]
    pub num_epochs: usize,          // 학습 에포크 횟수
    #[config(default = 64)]
    pub batch_size: usize,          // 배치 크기
    #[config(default = 4)]
    pub num_workers: usize,         // 데이터 로더 작업자(스레드) 수
    #[config(default = 42)]
    pub seed: u64,                  // 무작위 시드값
    #[config(default = 1e-4)]
    pub lr: f64,                    // 학습률 (Learning Rate)
}

/// ## RNN 학습 설정 구조체
#[derive(Config)]
pub struct RnnTrainingConfig {
    pub model: RnnModelConfig,        // RNN 모델 구조 설정
    pub optimizer: AdamConfig,      // Adam 옵티마이저 설정
    #[config(default = 15)]
    pub num_epochs: usize,          // 학습 에포크 횟수
    #[config(default = 64)]
    pub batch_size: usize,          // 배치 크기
    #[config(default = 4)]
    pub num_workers: usize,         // 데이터 로더 작업자(스레드) 수
    #[config(default = 42)]
    pub seed: u64,                  // 무작위 시드값
    #[config(default = 1e-4)]
    pub lr: f64,                    // 학습률 (Learning Rate)
}

/// ## LSTM 학습 설정 구조체
#[derive(Config)]
pub struct LstmTrainingConfig {
    pub model: LstmModelConfig,       // LSTM 모델 구조 설정
    pub optimizer: AdamConfig,      // Adam 옵티마이저 설정
    #[config(default = 15)]
    pub num_epochs: usize,          // 학습 에포크 횟수
    #[config(default = 64)]
    pub batch_size: usize,          // 배치 크기
    #[config(default = 4)]
    pub num_workers: usize,         // 데이터 로더 작업자(스레드) 수
    #[config(default = 42)]
    pub seed: u64,                  // 무작위 시드값
    #[config(default = 1e-4)]
    pub lr: f64,                    // 학습률 (Learning Rate)
}

/// ## CNN-LSTM 학습 설정 구조체
#[derive(Config)]
pub struct CnnLstmTrainingConfig {
    pub model: CnnLstmModelConfig,    // CNN-LSTM 모델 구조 설정
    pub optimizer: AdamConfig,      // Adam 옵티마이저 설정
    #[config(default = 15)]
    pub num_epochs: usize,          // 학습 에포크 횟수
    #[config(default = 64)]
    pub batch_size: usize,          // 배치 크기
    #[config(default = 4)]
    pub num_workers: usize,         // 데이터 로더 작업자(스레드) 수
    #[config(default = 42)]
    pub seed: u64,                  // 무작위 시드값
    #[config(default = 1e-4)]
    pub lr: f64,                    // 학습률 (Learning Rate)
}

/// ## MNIST CNN 학습 실행 함수
pub fn train_cnn<B: AutodiffBackend>(artifact_dir: &str, config: CnnTrainingConfig, device: B::Device) {
    std::fs::create_dir_all(artifact_dir).ok();
    config
        .save(format!("{}/config.json", artifact_dir))
        .expect("학습 설정을 저장하지 못했습니다.");

    let batcher_train = MnistBatcher::<B>::new(device.clone());
    let batcher_valid = MnistBatcher::<B::InnerBackend>::new(device.clone());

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

    let learner = LearnerBuilder::new(artifact_dir)
        .metric_train_numeric(AccuracyMetric::new())
        .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(CompactRecorder::new())
        .devices(vec![device.clone()])
        .num_epochs(config.num_epochs)
        .build(
            config.model.init::<B>(&device),
            config.optimizer.init(),
            config.lr,
        );

    let _model_trained = learner.fit(dataloader_train, dataloader_valid);
}

/// ## MNIST RNN 학습 실행 함수
pub fn train_rnn<B: AutodiffBackend>(artifact_dir: &str, config: RnnTrainingConfig, device: B::Device) {
    std::fs::create_dir_all(artifact_dir).ok();
    config
        .save(format!("{}/config.json", artifact_dir))
        .expect("학습 설정을 저장하지 못했습니다.");

    let batcher_train = MnistBatcher::<B>::new(device.clone());
    let batcher_valid = MnistBatcher::<B::InnerBackend>::new(device.clone());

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

    let learner = LearnerBuilder::new(artifact_dir)
        .metric_train_numeric(AccuracyMetric::new())
        .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(CompactRecorder::new())
        .devices(vec![device.clone()])
        .num_epochs(config.num_epochs)
        .build(
            config.model.init::<B>(&device),
            config.optimizer.init(),
            config.lr,
        );

    let _model_trained = learner.fit(dataloader_train, dataloader_valid);
}

/// ## MNIST LSTM 학습 실행 함수
pub fn train_lstm<B: AutodiffBackend>(artifact_dir: &str, config: LstmTrainingConfig, device: B::Device) {
    std::fs::create_dir_all(artifact_dir).ok();
    config
        .save(format!("{}/config.json", artifact_dir))
        .expect("학습 설정을 저장하지 못했습니다.");

    let batcher_train = MnistBatcher::<B>::new(device.clone());
    let batcher_valid = MnistBatcher::<B::InnerBackend>::new(device.clone());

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

    let learner = LearnerBuilder::new(artifact_dir)
        .metric_train_numeric(AccuracyMetric::new())
        .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(CompactRecorder::new())
        .devices(vec![device.clone()])
        .num_epochs(config.num_epochs)
        .build(
            config.model.init::<B>(&device),
            config.optimizer.init(),
            config.lr,
        );

    let _model_trained = learner.fit(dataloader_train, dataloader_valid);
}

/// ## MNIST CNN-LSTM 학습 실행 함수
pub fn train_cnn_lstm<B: AutodiffBackend>(artifact_dir: &str, config: CnnLstmTrainingConfig, device: B::Device) {
    std::fs::create_dir_all(artifact_dir).ok();
    config
        .save(format!("{}/config.json", artifact_dir))
        .expect("학습 설정을 저장하지 못했습니다.");

    let batcher_train = MnistBatcher::<B>::new(device.clone());
    let batcher_valid = MnistBatcher::<B::InnerBackend>::new(device.clone());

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

    let learner = LearnerBuilder::new(artifact_dir)
        .metric_train_numeric(AccuracyMetric::new())
        .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(CompactRecorder::new())
        .devices(vec![device.clone()])
        .num_epochs(config.num_epochs)
        .build(
            config.model.init::<B>(&device),
            config.optimizer.init(),
            config.lr,
        );

    let _model_trained = learner.fit(dataloader_train, dataloader_valid);
}
