# Real-time WebRTC VLM Multi-Object Detection

This project demonstrates real-time object detection on a live video stream from a phone to a browser using WebRTC and ONNX.

## One-Command Start

1.  Ensure you have Python 3.9+ installed on your machine.
2.  Install the required dependencies:
    `pip install -r requirements.txt` 
3.  Run the start script:
    `./start.sh`

## How to Use

1.  After starting the server, open your browser to `http://<YOUR_LAPTOP_IP>:8081`.
2.  A QR code will be displayed. Scan this with your phone's camera to connect.
3.  Allow camera permissions on your phone. The video stream with object detection overlays will appear on your laptop.

### Switching Modes

* **WASM Mode (Default)**: Runs object detection in the browser.
    `./start.sh`
* **Server Mode**: Runs object detection on the server.
    `MODE=server ./start.sh`

---

## Appendix: Design Report

### Design Choices
I chose to build the application with a Python `aiohttp` backend because it provides a simple, unified server for both the static file hosting (for the webpage) and the WebSocket signaling needed for WebRTC. For the frontend, I used vanilla JavaScript to keep the dependencies minimal.

### Low-Resource Mode Implementation
The low-resource mode runs entirely in the browser using `onnxruntime-web`. A quantized YOLOv4-tiny model is used to ensure high performance on CPUs. Video frames are downscaled to 416x416 before inference.

### Backpressure and Frame Thinning Policy
To maintain a target of ~15 FPS, the application uses a `requestAnimationFrame` loop with two controls:
1.  **Adaptive Sampling**: An inference is only started if enough time has passed since the last one (`frameInterval`).
2.  **Backpressure**: A boolean flag (`isInferencing`) prevents a new detection from starting if the previous one has not yet finished. This ensures that old frames are dropped if the system is overloaded, fulfilling the backpressure requirement.