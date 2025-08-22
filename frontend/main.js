// Check URL for mode, default to 'wasm'
const urlParams = new URLSearchParams(window.location.search);
const MODE = urlParams.get('mode') || 'wasm';
document.querySelector('h1').innerText += ` (${MODE.toUpperCase()} Mode)`;

// --- All variable declarations ---
const isSecure = window.location.protocol === 'https:';
const wsProtocol = isSecure ? 'wss:' : 'ws:';
const ws = new WebSocket(`${wsProtocol}//${window.location.host}/ws`);
const video = document.getElementById('video');
const overlay = document.getElementById('overlay');
const ctx = overlay.getContext('2d');
const peerConnection = new RTCPeerConnection({ iceServers: [{ urls: 'stun:stun.l.google.com:19302' }] });
const modelPath = './yolov4-tiny.onnx';
let session;
let isInferencing = false;
let lastInferenceTime = 0;
const targetFPS = 15;
const frameInterval = 1000 / targetFPS;
let modelLoadingPromise;

// Metrics variables
const startBtn = document.getElementById('start-bench');
const stopBtn = document.getElementById('stop-bench');
let benchmarkTimer;
let latencies = [];
let frameCount = 0;

// --- Main Logic ---
const isSender = /Mobi|Android/i.test(navigator.userAgent);
if (isSender) {
    startSending();
} else {
    startReceiving();
    generateQrCode();
}

function startReceiving() {
    console.log("Device is the receiver.");
    
    if (MODE === 'wasm') {
        modelLoadingPromise = loadObjectDetectionModel();
    }

    peerConnection.ontrack = (event) => {
        console.log("Video track received!");
        if (video.srcObject !== event.streams[0]) {
            video.srcObject = event.streams[0];
        }
    };

    video.addEventListener('playing', async () => {
        console.log("Video has started playing.");
        overlay.width = video.clientWidth;
        overlay.height = video.clientHeight;

        if (MODE === 'wasm') {
            await modelLoadingPromise;
            console.log("Model is loaded. Starting WASM detection loop.");
            runDetectionLoop();
        } else { // Server mode
            console.log("Starting SERVER detection loop.");
            setInterval(sendFrameToServer, 100);
        }
    });
}

// --- Server Mode Logic ---
function sendFrameToServer() {
    if (video.readyState < 2) return;
    const canvas = document.createElement('canvas');
    canvas.width = 416;
    canvas.height = 416;
    const context = canvas.getContext('2d');
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(blob => {
        if (ws.readyState === WebSocket.OPEN) {
            ws.send(blob);
        }
    }, 'image/jpeg', 0.8);
}

// --- WebSocket onmessage (UPDATED to handle both modes) ---
ws.onmessage = async (event) => {
    if (typeof event.data === 'string') {
        try {
            const message = JSON.parse(event.data);
            if (message.detections) {
                drawOverlays(message.detections);
                return;
            }
            // --- Existing Signaling Logic ---
            if (message.offer) { await peerConnection.setRemoteDescription(new RTCSessionDescription(message.offer)); const answer = await peerConnection.createAnswer(); await peerConnection.setLocalDescription(answer); ws.send(JSON.stringify({ answer: answer })); } 
            else if (message.answer) { await peerConnection.setRemoteDescription(new RTCSessionDescription(message.answer)); } 
            else if (message.iceCandidate) { await peerConnection.addIceCandidate(new RTCIceCandidate(message.iceCandidate)); }
        } catch (e) { console.error("Error parsing message:", e); }
    }
};

// --- All other working functions ---
function generateQrCode() { try { const qrElement = document.getElementById('qr-code'); const qr = qrcode(0, 'L'); qr.addData(window.location.href); qr.make(); qrElement.innerHTML = qr.createImgTag(4); } catch (e) { console.error("QR Code generation failed:", e); } }
async function startSending() { try { const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false }); stream.getTracks().forEach(track => peerConnection.addTrack(track, stream)); const offer = await peerConnection.createOffer(); await peerConnection.setLocalDescription(offer); ws.send(JSON.stringify({ offer: offer })); } catch (e) { console.error("Error starting sender:", e); } }
peerConnection.onicecandidate = (event) => { if (event.candidate) { ws.send(JSON.stringify({ iceCandidate: event.candidate })); } };
ws.onopen = () => { console.log("WebSocket connection established."); };
ws.onerror = (error) => { console.error("WebSocket error:", error); };
async function loadObjectDetectionModel() { try { session = await ort.InferenceSession.create(modelPath); console.log("ONNX session created."); } catch (e) { console.error("Failed to create ONNX session:", e); } }
function runDetectionLoop() { const now = Date.now(); if (now - lastInferenceTime > frameInterval && !isInferencing) { lastInferenceTime = now; isInferencing = true; detectObjects(); } requestAnimationFrame(runDetectionLoop); }
async function detectObjects() { const capture_ts = Date.now(); try { const modelInputSize = 416; const tensor = await preprocess(video, modelInputSize); const feeds = { 'input_1': tensor }; const results = await session.run(feeds); const detections = postprocess(results['conv2d_17'].data, results['conv2d_20'].data); drawOverlays(detections); const overlay_display_ts = Date.now(); if (stopBtn.disabled === false) { latencies.push(overlay_display_ts - capture_ts); frameCount++; } } catch (e) { console.error("Error during object detection:", e); } finally { isInferencing = false; } }
async function preprocess(videoElement, modelInputSize) { const canvas = document.createElement('canvas'); canvas.width = modelInputSize; canvas.height = modelInputSize; const context = canvas.getContext('2d'); context.drawImage(videoElement, 0, 0, modelInputSize, modelInputSize); const imageData = context.getImageData(0, 0, modelInputSize, modelInputSize); const { data } = imageData; const float32Data = new Float32Array(3 * modelInputSize * modelInputSize); for (let i = 0; i < modelInputSize * modelInputSize; i++) { float32Data[i] = data[i * 4] / 255; float32Data[i + modelInputSize * modelInputSize] = data[i * 4 + 1] / 255; float32Data[i + 2 * modelInputSize * modelInputSize] = data[i * 4 + 2] / 255; } return new ort.Tensor('float32', float32Data, [1, 3, modelInputSize, modelInputSize]); }
function postprocess(boxes, confs) { const detections = []; const numDetections = boxes.length / 4; for (let i = 0; i < numDetections; i++) { const classId = Math.round(confs[i * 2]); const score = confs[i * 2 + 1]; if (score > 0.5) { const [x1, y1, x2, y2] = [boxes[i * 4], boxes[i * 4 + 1], boxes[i * 4 + 2], boxes[i * 4 + 3]]; detections.push({ label: yoloLabels[classId], score: score.toFixed(2), xmin: x1, ymin: y1, xmax: x2, ymax: y2, }); } } return detections; }
function drawOverlays(detections) { ctx.clearRect(0, 0, overlay.width, overlay.height); detections.forEach(det => { const { xmin, ymin, xmax, ymax, label, score } = det; const x = xmin * overlay.width; const y = ymin * overlay.height; const width = (xmax - xmin) * overlay.width; const height = (ymax - ymin) * overlay.height; ctx.strokeStyle = '#00FF00'; ctx.lineWidth = 2; ctx.strokeRect(x, y, width, height); ctx.fillStyle = '#00FF00'; ctx.font = '16px sans-serif'; ctx.fillText(`${label} (${score})`, x, y > 10 ? y - 5 : 10); }); }
const yoloLabels = [ 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush' ];
const getMedian = (arr) => { const sorted = arr.slice().sort((a, b) => a - b); const mid = Math.floor(sorted.length / 2); return sorted.length % 2 !== 0 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2; };
const getP95 = (arr) => { const sorted = arr.slice().sort((a, b) => a - b); const index = Math.ceil(0.95 * sorted.length) - 1; return sorted[index]; };
startBtn.onclick = () => { latencies = []; frameCount = 0; startBtn.disabled = true; stopBtn.disabled = false; console.log("--- Starting 30s benchmark ---"); benchmarkTimer = setTimeout(stopBenchmark, 30000); };
stopBtn.onclick = () => { clearTimeout(benchmarkTimer); stopBenchmark(); };
function stopBenchmark() { startBtn.disabled = false; stopBtn.disabled = true; console.log("--- Benchmark finished ---"); if (latencies.length === 0) { console.error("No data collected."); return; } const durationSeconds = 30; const processedFPS = frameCount / durationSeconds; const metrics = { "median_e2e_latency_ms": getMedian(latencies), "p95_e2e_latency_ms": getP95(latencies), "processed_fps": processedFPS, "uplink_kbps": "N/A (WASM mode)", "downlink_kbps": "N/A (WASM mode)" }; console.log("--- METRICS JSON ---"); console.log("Copy the object below and save it as metrics.json"); console.log(JSON.stringify(metrics, null, 2)); }