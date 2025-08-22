import asyncio
from aiohttp import web
import logging
import numpy as np
import cv2
import onnxruntime as ort
import json
import time

# --- Model and Server Configuration ---
MODEL_PATH = './frontend/yolov4-tiny.onnx' # Path to the model file
PORT = 8081
YOLO_LABELS = [ 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush' ]

ort_session = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])
logging.basicConfig(level=logging.INFO)
clients = set()
frame_id_counter = 0

# --- Image Processing Functions ---
def preprocess(image_data):
    nparr = np.frombuffer(image_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (416, 416))
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    return np.expand_dims(img, axis=0)

def postprocess(boxes, confs):
    detections = []
    # The shape of confs is [1, num_detections, 2]
    # We need to access the data correctly
    num_detections = confs.shape[1] 

    for i in range(num_detections):
        # Get the inner array of [class_id, score]
        conf = confs[0, i, :]
        class_id = int(conf[0])
        score = conf[1]

        if score > 0.5:
            # The shape of boxes is [1, num_detections, 4]
            box = boxes[0, i, :]
            detections.append({
                "label": YOLO_LABELS[class_id],
                "score": round(float(score), 2),
                "xmin": float(box[0]), "ymin": float(box[1]),
                "xmax": float(box[2]), "ymax": float(box[3]),
            })
    return detections

# --- WebSocket Handler ---
async def websocket_handler(request):
    global frame_id_counter
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    clients.add(ws)
    logging.info(f"Client connected. Total clients: {len(clients)}")

    async for msg in ws:
        if msg.type == web.WSMsgType.TEXT:
            # Handle JSON signaling messages
            for client in clients:
                if client != ws: await client.send_str(msg.data)

        elif msg.type == web.WSMsgType.BINARY:
            # Handle binary image frames for inference
            recv_ts = int(time.time() * 1000)
            input_tensor = preprocess(msg.data)

            input_name = ort_session.get_inputs()[0].name
            output_names = [o.name for o in ort_session.get_outputs()]

            boxes, confs = ort_session.run(output_names, {input_name: input_tensor})

            inference_ts = int(time.time() * 1000)
            detections = postprocess(boxes, confs)

            response_payload = {
                "frame_id": frame_id_counter,
                "recv_ts": recv_ts,
                "inference_ts": inference_ts,
                "detections": detections
            } # [cite: 21, 22, 23, 24, 25, 26, 27, 28]
            await ws.send_json(response_payload)
            frame_id_counter += 1

    clients.remove(ws)
    logging.info(f"Client disconnected.")
    return ws

# --- Main Application Setup ---
app = web.Application()
app.router.add_get('/ws', websocket_handler)
app.router.add_get('/', lambda r: web.FileResponse('./frontend/index.html'))
app.router.add_static('/', './frontend')

if __name__ == '__main__':
    logging.info(f"Starting unified server on http://0.0.0.0:{PORT}")
    web.run_app(app, host='0.0.0.0', port=PORT)