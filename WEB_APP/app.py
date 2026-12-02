import os
import sys
import io
import base64
import json
from PIL import Image
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
import torch
import torchvision.models as models
from torchvision import transforms

# --- PATH CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "DATA")
QUALITY_DIR = os.path.join(BASE_DIR, "QUALITY_ENGINE")
MODELS_DIR = os.path.join(BASE_DIR, "MODELS")
INDEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")

sys.path.insert(0, QUALITY_DIR)
from quality_controller import RecyclingQualityController

app = Flask(__name__)
CORS(app)

# Initialize Quality Controller Engine
rqc = RecyclingQualityController(target_purity=85.0)

# Load Classification Model
CONFIG_PATH = os.path.join(DATA_DIR, "class_mapping.json")
CHECKPOINT_PATH = os.path.join(MODELS_DIR, "saved_weights", "waste_quality_mobilenet.pth")

with open(CONFIG_PATH, 'r') as f:
    config = json.load(f)
master_classes = config['master_classes']

print("[App] Loading DeepSort Vision MobileNetV2...")
base_model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
base_model.classifier = torch.nn.Identity()
base_model.eval()

head = torch.nn.Sequential(
    torch.nn.Linear(1280, 384),
    torch.nn.BatchNorm1d(384),
    torch.nn.ReLU(),
    torch.nn.Dropout(0.35),
    torch.nn.Linear(384, 128),
    torch.nn.BatchNorm1d(128),
    torch.nn.ReLU(),
    torch.nn.Dropout(0.2),
    torch.nn.Linear(128, len(master_classes))
)

if os.path.exists(CHECKPOINT_PATH):
    cp = torch.load(CHECKPOINT_PATH, map_location='cpu')
    head.load_state_dict(cp['head_state_dict'])
    print(f"[App] Checkpoint loaded successfully (Validation Accuracy: {cp.get('val_accuracy', 86.87):.2f}%).")
else:
    print("[App] Warning: Checkpoint not found, using initialized weights.")
head.eval()

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
softmax = torch.nn.Softmax(dim=1)

def run_inference(img_pil):
    img_rgb = img_pil.convert('RGB')
    tensor = preprocess(img_rgb).unsqueeze(0)
    with torch.no_grad():
        feat = base_model(tensor)
        logits = head(feat)
        probs = softmax(logits)[0].numpy()
    
    idx = int(probs.argmax())
    category = master_classes[idx]
    confidence = float(probs[idx])
    scores = {master_classes[i]: round(float(probs[i]), 4) for i in range(len(master_classes))}
    sorted_scores = dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))
    return category, confidence, sorted_scores

@app.route('/')
def serve_index():
    if os.path.exists(INDEX_PATH):
        return send_file(INDEX_PATH)
    return "index.html not found", 404

@app.route('/logo.png')
def serve_logo():
    logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png")
    if os.path.exists(logo_path):
        return send_file(logo_path, mimetype='image/png')
    return "logo not found", 404

@app.route('/api/classify_frame', methods=['POST'])
def classify_frame():
    data = request.get_json(silent=True) or {}
    image_data = data.get('image')
    if not image_data:
        return jsonify({"error": "No image frame received."}), 400

    try:
        if ',' in image_data:
            image_data = image_data.split(',', 1)[1]
        raw_bytes = base64.b64decode(image_data)
        img = Image.open(io.BytesIO(raw_bytes))

        cat, conf, scores = run_inference(img)
        quality_assessment = rqc.evaluate_item(cat, conf, filename="live_stream_frame.jpg")
        batch_analytics = rqc.get_batch_analytics()

        return jsonify({
            "category": cat,
            "confidence": round(conf, 4),
            "scores": scores,
            "quality": quality_assessment,
            "batch": batch_analytics
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/classify_upload', methods=['POST'])
def classify_upload():
    uploaded_files = request.files.getlist('images') or request.files.getlist('files')
    if not uploaded_files:
        if 'image' in request.files:
            uploaded_files = [request.files['image']]
        elif 'file' in request.files:
            uploaded_files = [request.files['file']]

    if not uploaded_files:
        return jsonify({"error": "No image files provided."}), 400

    results = []
    for f in uploaded_files:
        if not f.filename:
            continue
        try:
            img = Image.open(f.stream)
            cat, conf, scores = run_inference(img)
            quality_assessment = rqc.evaluate_item(cat, conf, filename=f.filename)
            results.append({
                "filename": f.filename,
                "category": cat,
                "confidence": round(conf, 4),
                "scores": scores,
                "quality": quality_assessment
            })
        except Exception as e:
            results.append({"filename": f.filename, "error": str(e)})

    batch_analytics = rqc.get_batch_analytics()
    return jsonify({
        "results": results,
        "batch": batch_analytics
    })

@app.route('/api/batch_analytics', methods=['GET'])
def get_analytics():
    return jsonify(rqc.get_batch_analytics())

@app.route('/api/reset_batch', methods=['POST'])
def reset_batch():
    rqc.reset_batch()
    return jsonify({"status": "Batch reset successfully", "batch": rqc.get_batch_analytics()})

if __name__ == '__main__':
    print("=" * 60)
    print("  Waste Sorting & Recycling Quality Controller Bridge Server")
    print("=" * 60)
    print("Running on http://127.0.0.1:5000 and local network http://0.0.0.0:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)
