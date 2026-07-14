use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use burn::backend::{ndarray::NdArray, ndarray::NdArrayDevice};
use burn::prelude::*;
use burn::record::CompactRecorder;
use burn::record::Recorder;
use crate::cnn_model::{CnnModel, CnnModelConfig};
use crate::rnn_model::{RnnModel, RnnModelConfig};
use crate::lstm_model::{LstmModel, LstmModelConfig};
use crate::cnn_lstm_model::{CnnLstmModel, CnnLstmModelConfig};

// HTML page content
const HTML_CONTENT: &str = r#"<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MNIST 손글씨 인식기 (CNN / RNN / LSTM 비교)</title>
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
            gap: 1.5rem;
            background: rgba(15, 23, 42, 0.5);
            border-radius: 16px;
            padding: 2rem;
            border: 1px solid var(--border-color);
        }

        .model-selector {
            display: flex;
            background: rgba(15, 23, 42, 0.6);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 4px;
            width: 100%;
        }
        
        .model-tab {
            flex: 1;
            background: transparent;
            border: none;
            color: var(--text-muted);
            padding: 0.6rem 0.5rem;
            border-radius: 8px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s;
            text-align: center;
            font-size: 0.85rem;
        }
        
        .model-tab.active {
            background: var(--accent-glow);
            color: white;
            box-shadow: 0 0 15px rgba(139, 92, 246, 0.4);
        }
        
        .model-tab.not-loaded {
            opacity: 0.5;
        }
 
        .prediction-display {
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 1rem;
        }
 
        .prediction-label {
            font-size: 1.1rem;
            color: var(--text-muted);
            font-weight: 600;
        }
 
        .prediction-val {
            font-size: 4.5rem;
            font-weight: 800;
            color: var(--accent-cyan);
            text-shadow: 0 0 20px rgba(6, 182, 212, 0.4);
            line-height: 1;
        }
 
        .probs-list {
            display: flex;
            flex-direction: column;
            gap: 0.7rem;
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

        .comparison-card {
            background: rgba(15, 23, 42, 0.4);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 1.2rem;
            width: 100%;
        }

        .comparison-title {
            font-size: 0.95rem;
            font-weight: 600;
            color: var(--text-main);
            margin-bottom: 0.8rem;
            border-left: 3px solid var(--accent-cyan);
            padding-left: 0.5rem;
        }

        .comparison-list {
            display: flex;
            flex-direction: column;
            gap: 0.6rem;
        }

        .comparison-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: rgba(30, 41, 59, 0.4);
            padding: 0.5rem 0.8rem;
            border-radius: 8px;
            border: 1px solid rgba(255, 255, 255, 0.02);
        }

        .comp-model-name {
            font-weight: 600;
            color: var(--text-muted);
            font-size: 0.9rem;
        }

        .comp-status {
            font-weight: 600;
            font-size: 0.9rem;
            color: var(--text-muted);
        }

        .comp-status.not-trained {
            color: #ef4444;
            font-size: 0.8rem;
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
            <p class="subtitle">CNN / RNN / LSTM 모델 성능 실시간 비교 데모</p>
        </div>
        
        <div class="canvas-card">
            <div class="canvas-wrapper">
                <canvas id="paintCanvas" width="280" height="280"></canvas>
            </div>
            <div class="controls">
                <button class="btn btn-clear" id="clearBtn">지우기</button>
                <button class="btn btn-predict" id="predictBtn">예측하기</button>
            </div>
            
            <div class="comparison-card">
                <h3 class="comparison-title">모델별 실시간 예측 비교</h3>
                <div class="comparison-list">
                    <div class="comparison-item" id="comp-cnn">
                        <span class="comp-model-name">CNN 분류 모델</span>
                        <span class="comp-status">대기 중</span>
                    </div>
                    <div class="comparison-item" id="comp-rnn">
                        <span class="comp-model-name">RNN 순차 분류 모델</span>
                        <span class="comp-status">대기 중</span>
                    </div>
                    <div class="comparison-item" id="comp-lstm">
                        <span class="comp-model-name">LSTM 순차 분류 모델</span>
                        <span class="comp-status">대기 중</span>
                    </div>
                    <div class="comparison-item" id="comp-cnn_lstm">
                        <span class="comp-model-name">CNN-LSTM 하이브리드</span>
                        <span class="comp-status">대기 중</span>
                    </div>
                </div>
            </div>
        </div>
        
        <div class="result-card">
            <div class="model-selector">
                <button class="model-tab active" id="tab-cnn" onclick="switchModel('cnn')">CNN</button>
                <button class="model-tab" id="tab-rnn" onclick="switchModel('rnn')">RNN</button>
                <button class="model-tab" id="tab-lstm" onclick="switchModel('lstm')">LSTM</button>
                <button class="model-tab" id="tab-cnn_lstm" onclick="switchModel('cnn_lstm')">CNN+LSTM</button>
            </div>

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
        ctx.lineWidth = 22;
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
 
        // State variables
        let latestResult = null;
        let activeModel = 'cnn';

        function switchModel(model) {
            activeModel = model;
            document.getElementById('tab-cnn').classList.remove('active');
            document.getElementById('tab-rnn').classList.remove('active');
            document.getElementById('tab-lstm').classList.remove('active');
            document.getElementById('tab-cnn_lstm').classList.remove('active');
            document.getElementById(`tab-${model}`).classList.add('active');
            
            renderActiveModelResult();
        }

        clearBtn.addEventListener('click', () => {
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            predVal.innerText = '-';
            latestResult = null;
            clearBars();
            
            document.getElementById('comp-cnn').querySelector('.comp-status').innerText = '대기 중';
            document.getElementById('comp-rnn').querySelector('.comp-status').innerText = '대기 중';
            document.getElementById('comp-lstm').querySelector('.comp-status').innerText = '대기 중';
            document.getElementById('comp-cnn_lstm').querySelector('.comp-status').innerText = '대기 중';
        });
 
        predictBtn.addEventListener('click', performPrediction);
 
        function autoPredict() {
            performPrediction();
        }
 
        // Bounding box logic
        function getBoundingBox() {
            const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
            let minX = canvas.width, minY = canvas.height, maxX = -1, maxY = -1;
            let hasPixels = false;
            
            for (let y = 0; y < canvas.height; y++) {
                for (let x = 0; x < canvas.width; x++) {
                    const idx = (y * canvas.width + x) * 4;
                    const r = imgData.data[idx];
                    if (r > 20) {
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
            if (!box) return;
            
            const tempCanvas = document.createElement('canvas');
            tempCanvas.width = 28;
            tempCanvas.height = 28;
            const tempCtx = tempCanvas.getContext('2d');
            
            tempCtx.fillStyle = '#000000';
            tempCtx.fillRect(0, 0, 28, 28);
            
            const targetSize = 20;
            const scale = targetSize / Math.max(box.width, box.height);
            const scaledW = box.width * scale;
            const scaledH = box.height * scale;
            
            const dx = (28 - scaledW) / 2;
            const dy = (28 - scaledH) / 2;
            
            tempCtx.drawImage(
                canvas,
                box.minX, box.minY, box.width, box.height,
                dx, dy, scaledW, scaledH
            );
            
            const imgData = tempCtx.getImageData(0, 0, 28, 28);
            const pixels = [];
            
            for (let i = 0; i < imgData.data.length; i += 4) {
                pixels.push(imgData.data[i]);
            }
 
            fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ pixels: pixels })
            })
            .then(res => res.json())
            .then(data => {
                latestResult = data;
                updateComparisonPanel(data);
                renderActiveModelResult();
            })
            .catch(err => console.error(err));
        }

        function updateComparisonPanel(data) {
            // CNN
            const cnnStatus = document.getElementById('comp-cnn').querySelector('.comp-status');
            if (data.cnn) {
                const conf = (Math.max(...data.cnn.probabilities) * 100).toFixed(1);
                cnnStatus.innerHTML = `<span style="font-size: 1.1rem; color: var(--accent-cyan); font-weight:800;">${data.cnn.prediction}</span> <span style="font-size: 0.8rem; color: var(--text-muted);">(${conf}%)</span>`;
                document.getElementById('tab-cnn').innerText = 'CNN';
                document.getElementById('tab-cnn').classList.remove('not-loaded');
            } else {
                cnnStatus.innerHTML = `<span class="not-trained">미학습</span>`;
                document.getElementById('tab-cnn').innerText = 'CNN (미학습)';
                document.getElementById('tab-cnn').classList.add('not-loaded');
            }

            // RNN
            const rnnStatus = document.getElementById('comp-rnn').querySelector('.comp-status');
            if (data.rnn) {
                const conf = (Math.max(...data.rnn.probabilities) * 100).toFixed(1);
                rnnStatus.innerHTML = `<span style="font-size: 1.1rem; color: var(--accent-cyan); font-weight:800;">${data.rnn.prediction}</span> <span style="font-size: 0.8rem; color: var(--text-muted);">(${conf}%)</span>`;
                document.getElementById('tab-rnn').innerText = 'RNN';
                document.getElementById('tab-rnn').classList.remove('not-loaded');
            } else {
                rnnStatus.innerHTML = `<span class="not-trained">미학습</span>`;
                document.getElementById('tab-rnn').innerText = 'RNN (미학습)';
                document.getElementById('tab-rnn').classList.add('not-loaded');
            }

            // LSTM
            const lstmStatus = document.getElementById('comp-lstm').querySelector('.comp-status');
            if (data.lstm) {
                const conf = (Math.max(...data.lstm.probabilities) * 100).toFixed(1);
                lstmStatus.innerHTML = `<span style="font-size: 1.1rem; color: var(--accent-cyan); font-weight:800;">${data.lstm.prediction}</span> <span style="font-size: 0.8rem; color: var(--text-muted);">(${conf}%)</span>`;
                document.getElementById('tab-lstm').innerText = 'LSTM';
                document.getElementById('tab-lstm').classList.remove('not-loaded');
            } else {
                lstmStatus.innerHTML = `<span class="not-trained">미학습</span>`;
                document.getElementById('tab-lstm').innerText = 'LSTM (미학습)';
                document.getElementById('tab-lstm').classList.add('not-loaded');
            }

            // CNN-LSTM
            const cnnLstmStatus = document.getElementById('comp-cnn_lstm').querySelector('.comp-status');
            if (data.cnn_lstm) {
                const conf = (Math.max(...data.cnn_lstm.probabilities) * 100).toFixed(1);
                cnnLstmStatus.innerHTML = `<span style="font-size: 1.1rem; color: var(--accent-cyan); font-weight:800;">${data.cnn_lstm.prediction}</span> <span style="font-size: 0.8rem; color: var(--text-muted);">(${conf}%)</span>`;
                document.getElementById('tab-cnn_lstm').innerText = 'CNN+LSTM';
                document.getElementById('tab-cnn_lstm').classList.remove('not-loaded');
            } else {
                cnnLstmStatus.innerHTML = `<span class="not-trained">미학습</span>`;
                document.getElementById('tab-cnn_lstm').innerText = 'CNN+LSTM (미학습)';
                document.getElementById('tab-cnn_lstm').classList.add('not-loaded');
            }
        }

        function renderActiveModelResult() {
            const predVal = document.getElementById('predVal');
            
            if (!latestResult) {
                predVal.innerText = '-';
                clearBars();
                return;
            }

            const modelData = latestResult[activeModel];
            if (!modelData) {
                predVal.innerHTML = `<span style="font-size: 1.8rem; color: #ef4444; font-weight: 600;">미학습</span>`;
                clearBars();
                return;
            }

            predVal.innerText = modelData.prediction;

            modelData.probabilities.forEach((prob, idx) => {
                const pct = (prob * 100).toFixed(1);
                document.getElementById(`fill-${idx}`).style.width = `${pct}%`;
                document.getElementById(`val-${idx}`).innerText = `${pct}%`;
                
                const item = document.getElementById(`prob-item-${idx}`);
                if (idx === modelData.prediction) {
                    item.classList.add('active');
                } else {
                    item.classList.remove('active');
                }
            });
        }

        function clearBars() {
            for (let i = 0; i < 10; i++) {
                document.getElementById(`fill-${i}`).style.width = '0%';
                document.getElementById(`val-${i}`).innerText = '0.0%';
                document.getElementById(`prob-item-${i}`).classList.remove('active');
            }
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

#[derive(serde::Serialize)]
struct ModelPrediction {
    prediction: usize,
    probabilities: Vec<f32>,
}

// HTTP POST response format
#[derive(serde::Serialize)]
struct PredictResponse {
    cnn: Option<ModelPrediction>,
    rnn: Option<ModelPrediction>,
    lstm: Option<ModelPrediction>,
    cnn_lstm: Option<ModelPrediction>,
}

fn find_best_checkpoint(model_dir: &str) -> Option<String> {
    let checkpoint_dir = format!("{}/checkpoint", model_dir);
    let mut best_epoch = 0;
    let mut best_model_path = None;

    if let Ok(entries) = std::fs::read_dir(&checkpoint_dir) {
        for entry in entries.flatten() {
            let filename = entry.file_name().to_string_lossy().into_owned();
            if filename.starts_with("model-") && filename.ends_with(".mpk") {
                if let Some(epoch_str) = filename.strip_prefix("model-").and_then(|s| s.strip_suffix(".mpk")) {
                    if let Ok(epoch) = epoch_str.parse::<usize>() {
                        if epoch > best_epoch {
                            best_epoch = epoch;
                            best_model_path = Some(format!("{}/{}", checkpoint_dir, filename.strip_suffix(".mpk").unwrap()));
                        }
                    }
                }
            }
        }
    }
    best_model_path
}

fn load_cnn_model(artifact_dir: &str, device: &NdArrayDevice) -> Option<CnnModel<NdArray>> {
    let cnn_dir = format!("{}/cnn", artifact_dir);
    let path = find_best_checkpoint(&cnn_dir)?;
    println!("👉 CNN 최신 체크포인트 로드 시도: {}", path);
    let record = CompactRecorder::new().load(path.into(), device).ok()?;
    Some(CnnModelConfig::new().init::<NdArray>(device).load_record(record))
}

fn load_rnn_model(artifact_dir: &str, device: &NdArrayDevice) -> Option<RnnModel<NdArray>> {
    let rnn_dir = format!("{}/rnn", artifact_dir);
    let path = find_best_checkpoint(&rnn_dir)?;
    println!("👉 RNN 최신 체크포인트 로드 시도: {}", path);
    let record = CompactRecorder::new().load(path.into(), device).ok()?;
    Some(RnnModelConfig::new().init::<NdArray>(device).load_record(record))
}

fn load_lstm_model(artifact_dir: &str, device: &NdArrayDevice) -> Option<LstmModel<NdArray>> {
    let lstm_dir = format!("{}/lstm", artifact_dir);
    let path = find_best_checkpoint(&lstm_dir)?;
    println!("👉 LSTM 최신 체크포인트 로드 시도: {}", path);
    let record = CompactRecorder::new().load(path.into(), device).ok()?;
    Some(LstmModelConfig::new().init::<NdArray>(device).load_record(record))
}

fn load_cnn_lstm_model(artifact_dir: &str, device: &NdArrayDevice) -> Option<CnnLstmModel<NdArray>> {
    let cnn_lstm_dir = format!("{}/cnn_lstm", artifact_dir);
    let path = find_best_checkpoint(&cnn_lstm_dir)?;
    println!("👉 CNN-LSTM 최신 체크포인트 로드 시도: {}", path);
    let record = CompactRecorder::new().load(path.into(), device).ok()?;
    Some(CnnLstmModelConfig::new().init::<NdArray>(device).load_record(record))
}

/// ## 손글씨 인식 GUI 서버 구동 함수
pub fn run_gui(artifact_dir: &str) {
    let device = NdArrayDevice::Cpu;

    println!("==================================================");
    println!("🔍 1. 학습 완료된 모델 체크포인트를 탐색 및 로드하는 중...");

    let cnn_model = load_cnn_model(artifact_dir, &device);
    let rnn_model = load_rnn_model(artifact_dir, &device);
    let lstm_model = load_lstm_model(artifact_dir, &device);
    let cnn_lstm_model = load_cnn_lstm_model(artifact_dir, &device);

    if cnn_model.is_none() && rnn_model.is_none() && lstm_model.is_none() && cnn_lstm_model.is_none() {
        println!("⚠️ 경고: 로드 가능한 모델이 하나도 존재하지 않습니다.");
        println!("👉 모델을 먼저 학습시켜주세요: cargo run --release -- --model <cnn|rnn|lstm|cnn-lstm>");
    } else {
        println!("✅ 모델 가중치 로드 성공!");
    }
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
                handle_client(stream, &cnn_model, &rnn_model, &lstm_model, &cnn_lstm_model, &device);
            }
            Err(e) => {
                eprintln!("클라이언트 연결 중 오류 발생: {}", e);
            }
        }
    }
}

/// ## 개별 클라이언트 요청 처리 함수
fn handle_client(
    mut stream: TcpStream,
    cnn: &Option<CnnModel<NdArray>>,
    rnn: &Option<RnnModel<NdArray>>,
    lstm: &Option<LstmModel<NdArray>>,
    cnn_lstm: &Option<CnnLstmModel<NdArray>>,
    device: &NdArrayDevice,
) {
    let mut buffer = Vec::new();
    let mut temp_buf = [0; 4096];
    let mut content_length = None;
    let mut body_start = None;

    loop {
        match stream.read(&mut temp_buf) {
            Ok(0) => break,
            Ok(n) => {
                buffer.extend_from_slice(&temp_buf[..n]);

                if body_start.is_none() {
                    if let Some(pos) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
                        body_start = Some(pos + 4);
                        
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

                if let Some(start) = body_start {
                    if let Some(len) = content_length {
                        if buffer.len() - start >= len {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }
            Err(_) => break,
        }

        if buffer.len() > 1024 * 1024 {
            break;
        }
    }

    if buffer.is_empty() {
        return;
    }

    let request_line = String::from_utf8_lossy(&buffer);
    
    if request_line.starts_with("GET / ") || request_line.starts_with("GET /index.html ") {
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            HTML_CONTENT.len(),
            HTML_CONTENT
        );
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.flush();
    }
    else if request_line.starts_with("POST /predict ") {
        if let (Some(start), Some(len)) = (body_start, content_length) {
            let body_str = String::from_utf8_lossy(&buffer[start..start + len]);
            
            if let Ok(req) = serde_json::from_str::<PredictRequest>(&body_str) {
                if req.pixels.len() == 784 {
                    // TensorData 생성 및 [1, 1, 28, 28] 차원으로 로드
                    let data = TensorData::new(req.pixels.clone(), [1, 1, 28, 28]);
                    let tensor = Tensor::<NdArray, 4>::from_data(data, device);
                    let tensor = tensor.div_scalar(255.0);
                    
                    // CNN Inference
                    let cnn_pred = cnn.as_ref().map(|model| {
                        let output = model.forward(tensor.clone());
                        let probs = burn::tensor::activation::softmax(output, 1);
                        let probs_vec = probs.to_data().into_vec::<f32>().unwrap();
                        let mut max_idx = 0;
                        let mut max_val = -1.0;
                        for (i, &val) in probs_vec.iter().enumerate() {
                            if val > max_val {
                                max_val = val;
                                max_idx = i;
                            }
                        }
                        ModelPrediction {
                            prediction: max_idx,
                            probabilities: probs_vec,
                        }
                    });
                    
                    // RNN Inference
                    let rnn_pred = rnn.as_ref().map(|model| {
                        let output = model.forward(tensor.clone());
                        let probs = burn::tensor::activation::softmax(output, 1);
                        let probs_vec = probs.to_data().into_vec::<f32>().unwrap();
                        let mut max_idx = 0;
                        let mut max_val = -1.0;
                        for (i, &val) in probs_vec.iter().enumerate() {
                            if val > max_val {
                                max_val = val;
                                max_idx = i;
                            }
                        }
                        ModelPrediction {
                            prediction: max_idx,
                            probabilities: probs_vec,
                        }
                    });
                    
                    // LSTM Inference
                    let lstm_pred = lstm.as_ref().map(|model| {
                        let output = model.forward(tensor.clone());
                        let probs = burn::tensor::activation::softmax(output, 1);
                        let probs_vec = probs.to_data().into_vec::<f32>().unwrap();
                        let mut max_idx = 0;
                        let mut max_val = -1.0;
                        for (i, &val) in probs_vec.iter().enumerate() {
                            if val > max_val {
                                max_val = val;
                                max_idx = i;
                            }
                        }
                        ModelPrediction {
                            prediction: max_idx,
                            probabilities: probs_vec,
                        }
                    });

                    // CNN-LSTM Inference
                    let cnn_lstm_pred = cnn_lstm.as_ref().map(|model| {
                        let output = model.forward(tensor.clone());
                        let probs = burn::tensor::activation::softmax(output, 1);
                        let probs_vec = probs.to_data().into_vec::<f32>().unwrap();
                        let mut max_idx = 0;
                        let mut max_val = -1.0;
                        for (i, &val) in probs_vec.iter().enumerate() {
                            if val > max_val {
                                max_val = val;
                                max_idx = i;
                            }
                        }
                        ModelPrediction {
                            prediction: max_idx,
                            probabilities: probs_vec,
                        }
                    });
                    
                    let resp = PredictResponse {
                        cnn: cnn_pred,
                        rnn: rnn_pred,
                        lstm: lstm_pred,
                        cnn_lstm: cnn_lstm_pred,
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
        
        let response = "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.flush();
    }
    else {
        let response = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.flush();
    }
}
