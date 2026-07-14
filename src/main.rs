mod data;
mod cnn_model;
mod rnn_model;
mod lstm_model;
mod cnn_lstm_model;
mod training;
mod gui;

use burn::backend::{Autodiff, NdArray, Wgpu};
use burn::optim::AdamConfig;

/// ## 메인 진입점 (Main Entry Point)
/// 
/// 커맨드 라인 인자를 분석하여 GUI 실행 또는 특정 모델(CNN, RNN, LSTM)의 GPU(Wgpu)/CPU(NdArray) 백엔드 학습을 분기합니다.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let use_cpu = args.contains(&"--cpu".to_string());
    let run_gui = args.contains(&"--gui".to_string());
    
    // Parse model argument: "--model cnn" or "--model rnn" or "--model lstm"
    let mut model_type = "cnn".to_string();
    for arg in &args {
        if arg.starts_with("--model=") {
            if let Some(val) = arg.split('=').nth(1) {
                model_type = val.to_lowercase();
            }
        }
    }
    if let Some(pos) = args.iter().position(|x| x == "--model") {
        if pos + 1 < args.len() {
            model_type = args[pos + 1].to_lowercase();
        }
    }
    
    // 아티팩트 및 체크포인트가 저장될 디렉토리 경로
    let artifact_dir = "./tmp/burn-mnist";

    if run_gui {
        gui::run_gui(artifact_dir);
        return;
    }
    
    // 백엔드 및 디바이스 선택 후 학습 실행
    if use_cpu {
        println!("==================================================");
        println!("🚀 CPU (NdArray) 백엔드를 사용하여 학습을 시작합니다. (모델: {})", model_type.to_uppercase());
        println!("==================================================");
        
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        
        match model_type.as_str() {
            "cnn" => {
                use crate::cnn_model::CnnModelConfig;
                use crate::training::{train_cnn, CnnTrainingConfig};
                let config = CnnTrainingConfig::new(CnnModelConfig::new(), AdamConfig::new());
                train_cnn::<Autodiff<NdArray>>(&format!("{}/cnn", artifact_dir), config, device);
            }
            "rnn" => {
                use crate::rnn_model::RnnModelConfig;
                use crate::training::{train_rnn, RnnTrainingConfig};
                let config = RnnTrainingConfig::new(RnnModelConfig::new(), AdamConfig::new());
                train_rnn::<Autodiff<NdArray>>(&format!("{}/rnn", artifact_dir), config, device);
            }
            "lstm" => {
                use crate::lstm_model::LstmModelConfig;
                use crate::training::{train_lstm, LstmTrainingConfig};
                let config = LstmTrainingConfig::new(LstmModelConfig::new(), AdamConfig::new());
                train_lstm::<Autodiff<NdArray>>(&format!("{}/lstm", artifact_dir), config, device);
            }
            "cnn-lstm" => {
                use crate::cnn_lstm_model::CnnLstmModelConfig;
                use crate::training::{train_cnn_lstm, CnnLstmTrainingConfig};
                let config = CnnLstmTrainingConfig::new(CnnLstmModelConfig::new(), AdamConfig::new());
                train_cnn_lstm::<Autodiff<NdArray>>(&format!("{}/cnn_lstm", artifact_dir), config, device);
            }
            _ => {
                eprintln!("❌ 알 수 없는 모델 타입: {}. cnn, rnn, lstm, cnn-lstm 중 하나를 선택하세요.", model_type);
            }
        }
    } else {
        println!("==================================================");
        println!("🚀 GPU (Wgpu) 백엔드를 사용하여 학습을 시작합니다. (모델: {})", model_type.to_uppercase());
        println!("👉 CPU에서 실행하려면 다음 인자를 넘겨 실행하세요:");
        println!("   cargo run --release -- --cpu");
        println!("==================================================");
        
        let device = burn::backend::wgpu::WgpuDevice::default();
        
        match model_type.as_str() {
            "cnn" => {
                use crate::cnn_model::CnnModelConfig;
                use crate::training::{train_cnn, CnnTrainingConfig};
                let config = CnnTrainingConfig::new(CnnModelConfig::new(), AdamConfig::new());
                train_cnn::<Autodiff<Wgpu>>(&format!("{}/cnn", artifact_dir), config, device);
            }
            "rnn" => {
                use crate::rnn_model::RnnModelConfig;
                use crate::training::{train_rnn, RnnTrainingConfig};
                let config = RnnTrainingConfig::new(RnnModelConfig::new(), AdamConfig::new());
                train_rnn::<Autodiff<Wgpu>>(&format!("{}/rnn", artifact_dir), config, device);
            }
            "lstm" => {
                use crate::lstm_model::LstmModelConfig;
                use crate::training::{train_lstm, LstmTrainingConfig};
                let config = LstmTrainingConfig::new(LstmModelConfig::new(), AdamConfig::new());
                train_lstm::<Autodiff<Wgpu>>(&format!("{}/lstm", artifact_dir), config, device);
            }
            "cnn-lstm" => {
                use crate::cnn_lstm_model::CnnLstmModelConfig;
                use crate::training::{train_cnn_lstm, CnnLstmTrainingConfig};
                let config = CnnLstmTrainingConfig::new(CnnLstmModelConfig::new(), AdamConfig::new());
                train_cnn_lstm::<Autodiff<Wgpu>>(&format!("{}/cnn_lstm", artifact_dir), config, device);
            }
            _ => {
                eprintln!("❌ 알 수 없는 모델 타입: {}. cnn, rnn, lstm, cnn-lstm 중 하나를 선택하세요.", model_type);
            }
        }
    }
}
