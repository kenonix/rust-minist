mod data;
mod model;
mod training;
mod gui;

use burn::backend::{Autodiff, NdArray, Wgpu};
use burn::optim::AdamConfig;
use crate::model::ModelConfig;
use crate::training::{train, TrainingConfig};

/// ## 메인 진입점 (Main Entry Point)
/// 
/// 커맨드 라인 인자를 분석하여 GUI 실행 또는 GPU(Wgpu)/CPU(NdArray) 백엔드를 선택해 MNIST CNN 학습을 시작합니다.
fn main() {
    // 1. 커맨드 라인 인자 분석
    let args: Vec<String> = std::env::args().collect();
    let use_cpu = args.contains(&"--cpu".to_string());
    let run_gui = args.contains(&"--gui".to_string());
    
    // 아티팩트 및 체크포인트가 저장될 디렉토리 경로
    let artifact_dir = "./tmp/burn-mnist";

    if run_gui {
        gui::run_gui(artifact_dir);
        return;
    }
    
    // 2. 백엔드 및 디바이스 선택 후 학습 실행
    if use_cpu {
        println!("==================================================");
        println!("🚀 CPU (NdArray) 백엔드를 사용하여 학습을 시작합니다.");
        println!("==================================================");
        
        // NdArray 장치 설정 (CPU 고정)
        let device = burn::backend::ndarray::NdArrayDevice::Cpu;
        
        // 모델 및 학습 설정 인스턴스화
        let config = TrainingConfig::new(
            ModelConfig::new(), // CNN 구조 기본 설정
            AdamConfig::new(),  // Adam 최적화 기본 설정
        );
        
        // CPU 학습 시작 (Autodiff<NdArray> 백엔드)
        train::<Autodiff<NdArray>>(artifact_dir, config, device);
    } else {
        println!("==================================================");
        println!("🚀 GPU (Wgpu) 백엔드를 사용하여 학습을 시작합니다.");
        println!("👉 CPU에서 실행하려면 다음 인자를 넘겨 실행하세요:");
        println!("   cargo run --release -- --cpu");
        println!("==================================================");
        
        // Wgpu 장치 설정 (기본 최적 GPU 탐색)
        let device = burn::backend::wgpu::WgpuDevice::default();
        
        // 모델 및 학습 설정 인스턴스화
        let config = TrainingConfig::new(
            ModelConfig::new(), // CNN 구조 기본 설정
            AdamConfig::new(),  // Adam 최적화 기본 설정
        );
        
        // GPU 학습 시작 (Autodiff<Wgpu> 백엔드)
        train::<Autodiff<Wgpu>>(artifact_dir, config, device);
    }
}
