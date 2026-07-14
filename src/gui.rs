use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use burn::backend::{ndarray::NdArray, ndarray::NdArrayDevice};
use burn::prelude::*;
use burn::record::CompactRecorder;
use burn::record::Recorder;
use crate::model::Model;
use crate::model::ModelConfig;

// HTML page content
const HTML_CONTENT: &str = r#"<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MNIST 손글씨 인식기 (Burn Framework)</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-primary: #0f172a;
            --bg-secondary: #1e293b;
            --accent-glow: #8b5cf6;
            --accent-cyan: #06b6d4;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --border-color: #334155;
        }
        
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }
        
        body {
            font-family: 'Outfit', sans-serif;
            background-color: var(--bg-primary);
            color: var(--text-main);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 2rem;
            overflow-x: hidden;
        }

        .container {
            max-width: 1000px;
            width: 100%;
            background: rgba(30, 41, 59, 0.7);
            backdrop-filter: blur(12px);
            border: 1px solid var(--border-color);
            border-radius: 24px;
            padding: 3rem;
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.4), 0 0 50px rgba(139, 92, 246, 0.15);
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 3rem;
            position: relative;
        }

        @media (max-width: 768px) {
            .container {
                grid-template-columns: 1fr;
                padding: 1.5rem;
                gap: 2rem;
            }
        }

        .header-section {
            grid-column: 1 / -1;
            text-align: center;
            margin-bottom: 1rem;
        }

        h1 {
            font-size: 2.5rem;
            font-weight: 800;
            background: linear-gradient(135deg, #a78bfa 0%, #06b6d4 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }

        .subtitle {
            color: var(--text-muted);
            font-size: 1rem;
        }

        .canvas-card {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 1.5rem;
        }

        .canvas-wrapper {
            position: relative;
            background: #000;
            border: 3px solid var(--border-color);
            border-radius: 16px;
            box-shadow: inset 0 0 20px rgba(139, 92, 246, 0.2);
            overflow: hidden;
            cursor: crosshair;
            transition: border-color 0.3s;
        }

        .canvas-wrapper:hover {
            border-color: var(--accent-glow);
        }

        canvas {
            display: block;
        }

        .controls {
            display: flex;
            gap: 1rem;
            width: 100%;
        }

        .btn {
            flex: 1;
            padding: 0.8rem 1.5rem;
            border: none;
            border-radius: 12px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s;
            font-size: 0.95rem;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.5rem;
        }

        .btn-clear {
            background: rgba(239, 68, 68, 0.1);
            color: #ef4444;
            border: 1px solid rgba(239, 68, 68, 0.2);
        }

        .btn-clear:hover {
            background: #ef4444;
            color: white;
            box-shadow: 0 0 15px rgba(239, 68, 68, 0.4);
        }

        .btn-predict {
            background: linear-gradient(135deg, var(--accent-glow) 0%, #7c3aed 100%);
            color: white;
            box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);
        }

        .btn-predict:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(139, 92, 246, 0.5);
        }

        .result-card {
            display: flex;
            flex-direction: column;
            gap: 2rem;
            background: rgba(15, 23, 42, 0.5);
            border-radius: 16px;
            padding: 2rem;
            border: 1px solid var(--border-color);
        }

        .prediction-display {
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 1.5rem;
        }

        .prediction-label {
            font-size: 1.1rem;
            color: var(--text-muted);
            font-weight: 600;
        }

        .prediction-val {
            font-size: 5rem;
            font-weight: 800;
            color: var(--accent-cyan);
            text-shadow: 0 0 20px rgba(6, 182, 212, 0.4);
            line-height: 1;
        }

        .probs-list {
            display: flex;
            flex-direction: column;
            gap: 0.8rem;
        }

        .prob-item {
            display: flex;
            align-items: center;
            gap: 1rem;
        }

        .digit-label {
            width: 1.5rem;
            font-weight: 600;
            font-size: 1.1rem;
            color: var(--text-muted);
        }

        .prob-bar-bg {
            flex: 1;
            height: 12px;
            background: #0f172a;
            border-radius: 6px;
            overflow: hidden;
            border: 1px solid rgba(255, 255, 255, 0.05);
        }

        .prob-bar-fill {
            height: 100%;
            width: 0%;
            background: linear-gradient(90deg, var(--accent-glow) 0%, var(--accent-cyan) 100%);
            border-radius: 6px;
            transition: width 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }

        .prob-val {
            width: 3.5rem;
            text-align: right;
            font-size: 0.95rem;
            font-weight: 600;
            color: var(--text-muted);
        }

        .prob-item.active .digit-label {
            color: var(--accent-cyan);
        }

        .prob-item.active .prob-bar-fill {
            background: linear-gradient(90deg, #a78bfa 0%, #06b6d4 100%);
            box-shadow: 0 0 10px rgba(6, 182, 212, 0.5);
        }

        .prob-item.active .prob-val {
            color: var(--text-main);
        }

        .footer {
            margin-top: 2rem;
            font-size: 0.85rem;
            color: var(--text-muted);
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header-section">
            <h1>MNIST 손글씨 인식기</h1>
            <p class="subtitle">Rust & Burn 딥러닝 프레임워크 실시간 검증 웹 데모</p>
        </div>
        
        <div class="canvas-card">
            <div class="canvas-wrapper">
                <canvas id="paintCanvas" width="280" height="280"></canvas>
            </div>
            <div class="controls">
                <button class="btn btn-clear" id="clearBtn">지우기</button>
                <button class="btn btn-predict" id="predictBtn">예측하기</button>
            </div>
        </div>
        
        <div class="result-card">
            <div class="prediction-display">
                <span class="prediction-label">예측 결과 (Prediction)</span>
                <span class="prediction-val" id="predVal">-</span>
            </div>
            
            <div class="probs-list" id="probsList">
                <!-- 0-9 bars -->
            </div>
        </div>
    </div>
    
    <div class="footer">
        Powered by Rust 🦀 & Burn 🔥
    </div>

    <script>
        const canvas = document.getElementById('paintCanvas');
        const ctx = canvas.getContext('2d');
        const clearBtn = document.getElementById('clearBtn');
        const predictBtn = document.getElementById('predictBtn');
        const predVal = document.getElementById('predVal');
        const probsList = document.getElementById('probsList');

        // Draw digit bars
        for (let i = 0; i < 10; i++) {
            const item = document.createElement('div');
            item.className = 'prob-item';
            item.id = `prob-item-${i}`;
            item.innerHTML = `
                <span class="digit-label">${i}</span>
                <div class="prob-bar-bg">
                    <div class="prob-bar-fill" id="fill-${i}"></div>
                </div>
                <span class="prob-val" id="val-${i}">0.0%</span>
            `;
            probsList.appendChild(item);
        }

        // Setup drawing state
        let isDrawing = false;
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 22; // 선 두께를 약간 넓혀 축소 시 선이 뭉개지는 것을 방지
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        
        // Fill canvas with black background
        ctx.fillStyle = '#000000';
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        // Drawing Event Listeners
        canvas.addEventListener('mousedown', startDrawing);
        canvas.addEventListener('mousemove', draw);
        window.addEventListener('mouseup', stopDrawing);

        canvas.addEventListener('touchstart', (e) => {
            const touch = e.touches[0];
            const mouseEvent = new MouseEvent('mousedown', {
                clientX: touch.clientX,
                clientY: touch.clientY
            });
            canvas.dispatchEvent(mouseEvent);
        });
        canvas.addEventListener('touchmove', (e) => {
            const touch = e.touches[0];
            const mouseEvent = new MouseEvent('mousemove', {
                clientX: touch.clientX,
                clientY: touch.clientY
            });
            canvas.dispatchEvent(mouseEvent);
        });
        window.addEventListener('touchend', () => {
            const mouseEvent = new MouseEvent('mouseup', {});
            window.dispatchEvent(mouseEvent);
        });

        function getMousePos(e) {
            const rect = canvas.getBoundingClientRect();
            return {
                x: e.clientX - rect.left,
                y: e.clientY - rect.top
            };
        }

        function startDrawing(e) {
            isDrawing = true;
            const pos = getMousePos(e);
            ctx.beginPath();
            ctx.moveTo(pos.x, pos.y);
        }

        function draw(e) {
            if (!isDrawing) return;
            const pos = getMousePos(e);
            ctx.lineTo(pos.x, pos.y);
            ctx.stroke();
        }

        function stopDrawing() {
            if (isDrawing) {
                isDrawing = false;
                autoPredict();
            }
        }

        clearBtn.addEventListener('click', () => {
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            predVal.innerText = '-';
            for (let i = 0; i < 10; i++) {
                document.getElementById(`fill-${i}`).style.width = '0%';
                document.getElementById(`val-${i}`).innerText = '0.0%';
                document.getElementById(`prob-item-${i}`).classList.remove('active');
            }
        });

        predictBtn.addEventListener('click', performPrediction);

        function autoPredict() {
            performPrediction();
        }

        // 사용자가 그린 글씨의 바운딩 박스를 계산하는 함수
        function getBoundingBox() {
            const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
            let minX = canvas.width, minY = canvas.height, maxX = -1, maxY = -1;
            let hasPixels = false;
            
            for (let y = 0; y < canvas.height; y++) {
                for (let x = 0; x < canvas.width; x++) {
                    const idx = (y * canvas.width + x) * 4;
                    const r = imgData.data[idx]; // 빨간색 채널 값 (그려진 흰색 글씨 판정)
                    if (r > 20) { // 검은색이 아닌 영역 기준값
                        if (x < minX) minX = x;
                        if (x > maxX) maxX = x;
                        if (y < minY) minY = y;
                        if (y > maxY) maxY = y;
                        hasPixels = true;
                    }
                }
            }
            
            if (!hasPixels) {
                return null;
            }
            
            return {
                minX: minX,
                minY: minY,
                maxX: maxX,
                maxY: maxY,
                width: maxX - minX + 1,
                height: maxY - minY + 1
            };
        }

        function performPrediction() {
            const box = getBoundingBox();
            if (!box) return; // 그린 내용이 없으면 중단
            
            // 28x28의 임시 캔버스 생성
            const tempCanvas = document.createElement('canvas');
            tempCanvas.width = 28;
            tempCanvas.height = 28;
            const tempCtx = tempCanvas.getContext('2d');
            
            // 배경을 검은색으로 초기화
            tempCtx.fillStyle = '#000000';
            tempCtx.fillRect(0, 0, 28, 28);
            
            // MNIST 데이터셋 표준에 맞춰 글씨의 긴 축이 20픽셀이 되도록 비율 조정
            const targetSize = 20;
            const scale = targetSize / Math.max(box.width, box.height);
            const scaledW = box.width * scale;
            const scaledH = box.height * scale;
            
            // 28x28 캔버스의 중앙에 정렬되도록 오프셋 계산 (패딩 적용)
            const dx = (28 - scaledW) / 2;
            const dy = (28 - scaledH) / 2;
            
            // 바운딩 박스 영역만 추출하여 임시 캔버스 중앙에 축소 묘사
            tempCtx.drawImage(
                canvas,
                box.minX, box.minY, box.width, box.height, // 원본 영역 추출
                dx, dy, scaledW, scaledH                    // 목표 위치/크기에 묘사
            );
            
            // 28x28 이미지의 픽셀 데이터 획득
            const imgData = tempCtx.getImageData(0, 0, 28, 28);
            const pixels = [];
            
            // 그레이스케일 값으로 일차원 리스트 구성
            for (let i = 0; i < imgData.data.length; i += 4) {
                pixels.push(imgData.data[i]);
            }

            // 백엔드로 추론 요청 전송
            fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ pixels: pixels })
            })
            .then(res => res.json())
            .then(data => {
                // 결과 및 확률 바 차트 업데이트
                predVal.innerText = data.prediction;
                
                data.probabilities.forEach((prob, idx) => {
                    const pct = (prob * 100).toFixed(1);
                    document.getElementById(`fill-${idx}`).style.width = `${pct}%`;
                    document.getElementById(`val-${idx}`).innerText = `${pct}%`;
                    
                    const item = document.getElementById(`prob-item-${idx}`);
                    if (idx === data.prediction) {
                        item.classList.add('active');
                    } else {
                        item.classList.remove('active');
                    }
                });
            })
            .catch(err => console.error(err));
        }
    </script>
</body>
</html>
"#;

// HTTP POST request format
#[derive(serde::Deserialize)]
struct PredictRequest {
    pixels: Vec<f32>,
}

// HTTP POST response format
#[derive(serde::Serialize)]
struct PredictResponse {
    prediction: usize,
    probabilities: Vec<f32>,
}

/// ## 손글씨 인식 GUI 서버 구동 함수
/// 
/// 학습 완료된 모델을 로드하여, 브라우저에서 마우스로 그린 숫자를 
/// 실시간으로 예측하는 로컬 웹 서버(127.0.0.1:8080)를 띄웁니다.
pub fn run_gui(artifact_dir: &str) {
    let device = NdArrayDevice::Cpu;

    println!("==================================================");
    println!("🔍 1. 학습 완료된 모델 체크포인트를 탐색 및 로드하는 중...");

    // 디렉토리를 탐색하여 가장 큰 에포크 번호를 가진 모델 파일을 식별합니다.
    let checkpoint_dir = format!("{}/checkpoint", artifact_dir);
    let mut best_epoch = 0;
    let mut best_model_path = None;

    if let Ok(entries) = std::fs::read_dir(&checkpoint_dir) {
        for entry in entries.flatten() {
            let filename = entry.file_name().to_string_lossy().into_owned();
            // 파일명이 "model-"로 시작하고 ".mpk"로 끝나는 경우 분석
            if filename.starts_with("model-") && filename.ends_with(".mpk") {
                if let Some(epoch_str) = filename.strip_prefix("model-").and_then(|s| s.strip_suffix(".mpk")) {
                    if let Ok(epoch) = epoch_str.parse::<usize>() {
                        if epoch > best_epoch {
                            best_epoch = epoch;
                            // 확장자 .mpk를 제외한 경로를 load에 넘겨야 합니다.
                            best_model_path = Some(format!("{}/{}", checkpoint_dir, filename.strip_suffix(".mpk").unwrap()));
                        }
                    }
                }
            }
        }
    }

    let model_path = match best_model_path {
        Some(path) => {
            println!("👉 발견된 최신 체크포인트 에포크: {} (경로: {})", best_epoch, path);
            path
        }
        None => {
            // 기본값 설정
            let default_path = format!("{}/model-10", checkpoint_dir);
            println!("⚠️ 체크포인트를 찾지 못했습니다. 기본 경로({}) 로드를 시도합니다.", default_path);
            default_path
        }
    };
    
    // CompactRecorder를 사용해 가중치 로드
    let record = CompactRecorder::new()
        .load(model_path.into(), &device)
        .expect("학습된 모델 체크포인트를 로드할 수 없습니다. 먼저 학습을 진행해 주세요. (명령어: cargo run --release)");
        
    // 모델 구조체 인스턴스화 후 가중치 적용
    let model: Model<NdArray> = ModelConfig::new().init(&device).load_record(record);
    println!("✅ 모델 가중치 로드 성공!");
    println!("==================================================");

    // TCP 리스너 설정
    let addr = "127.0.0.1:8080";
    let listener = TcpListener::bind(addr).expect("포트 8080을 바인딩할 수 없습니다.");
    
    println!("🚀 MNIST 손글씨 인식 GUI 서버가 시작되었습니다!");
    println!("👉 웹 브라우저를 열고 다음 주소에 접속하세요: http://{}", addr);
    println!("👉 중단하려면 터미널에서 Ctrl+C를 누르세요.");
    println!("==================================================");

    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                handle_client(stream, &model, &device);
            }
            Err(e) => {
                eprintln!("클라이언트 연결 중 오류 발생: {}", e);
            }
        }
    }
}

/// ## 개별 클라이언트 요청 처리 함수
fn handle_client(mut stream: TcpStream, model: &Model<NdArray>, device: &NdArrayDevice) {
    let mut buffer = Vec::new();
    let mut temp_buf = [0; 4096];
    let mut content_length = None;
    let mut body_start = None;

    // HTTP 요청 데이터를 소켓으로부터 견고하게 끝까지 읽어들입니다.
    loop {
        match stream.read(&mut temp_buf) {
            Ok(0) => break, // 소켓 닫힘
            Ok(n) => {
                buffer.extend_from_slice(&temp_buf[..n]);

                // 헤더 종료 여부 확인 (\r\n\r\n)
                if body_start.is_none() {
                    if let Some(pos) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
                        body_start = Some(pos + 4);
                        
                        // Content-Length 파싱
                        let headers = String::from_utf8_lossy(&buffer[..pos]);
                        for line in headers.lines() {
                            if line.to_lowercase().starts_with("content-length:") {
                                if let Some(val) = line.split(':').nth(1) {
                                    if let Ok(len) = val.trim().parse::<usize>() {
                                        content_length = Some(len);
                                    }
                                }
                            }
                        }
                    }
                }

                // 바디 본문을 Content-Length 크기만큼 모두 읽었는지 확인
                if let Some(start) = body_start {
                    if let Some(len) = content_length {
                        if buffer.len() - start >= len {
                            break;
                        }
                    } else {
                        // POST가 아니거나 Content-Length가 없으면 즉시 종료 (예: GET 요청)
                        break;
                    }
                }
            }
            Err(_) => break,
        }

        // 비정상적으로 큰 요청 처리 방지 (최대 1MB)
        if buffer.len() > 1024 * 1024 {
            break;
        }
    }

    if buffer.is_empty() {
        return;
    }

    let request_line = String::from_utf8_lossy(&buffer);
    
    // 1. GET / 요청 처리 -> HTML 전송
    if request_line.starts_with("GET / ") || request_line.starts_with("GET /index.html ") {
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            HTML_CONTENT.len(),
            HTML_CONTENT
        );
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.flush();
    }
    // 2. POST /predict 요청 처리 -> 모델 연산 수행 및 JSON 반환
    else if request_line.starts_with("POST /predict ") {
        if let (Some(start), Some(len)) = (body_start, content_length) {
            // 바디에서 JSON 데이터 추출
            let body_str = String::from_utf8_lossy(&buffer[start..start + len]);
            
            if let Ok(req) = serde_json::from_str::<PredictRequest>(&body_str) {
                // 픽셀 배열은 784개 (28x28)여야 합니다.
                if req.pixels.len() == 784 {
                    // TensorData 생성 및 [1, 1, 28, 28] 차원으로 로드
                    let data = TensorData::new(req.pixels.clone(), [1, 1, 28, 28]);
                    let tensor = Tensor::<NdArray, 4>::from_data(data, device);
                    
                    // 정규화 수행 [0.0, 255.0] -> [0.0, 1.0]
                    let tensor = tensor.div_scalar(255.0);
                    
                    // 모델 순방향 연산 (Inference)
                    let output = model.forward(tensor);
                    
                    // Logits에 소프트맥스 적용하여 확률 분포 도출
                    let probs = burn::tensor::activation::softmax(output, 1);
                    let probs_vec = probs.to_data().into_vec::<f32>().unwrap();
                    
                    // 가장 높은 확률을 가진 인덱스(예측 클래스) 탐색
                    let mut max_idx = 0;
                    let mut max_val = -1.0;
                    for (i, &val) in probs_vec.iter().enumerate() {
                        if val > max_val {
                            max_val = val;
                            max_idx = i;
                        }
                    }
                    
                    let resp = PredictResponse {
                        prediction: max_idx,
                        probabilities: probs_vec,
                    };
                    
                    let resp_str = serde_json::to_string(&resp).unwrap();
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_str.len(),
                        resp_str
                    );
                    let _ = stream.write_all(response.as_bytes());
                    let _ = stream.flush();
                    return;
                }
            }
        }
        
        // 올바르지 않은 요청에 대한 에러 응답
        let response = "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.flush();
    }
    // 3. 기타 요청 처리 -> 404
    else {
        let response = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.flush();
    }
}
