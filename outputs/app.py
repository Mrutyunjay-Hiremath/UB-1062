import gradio as gr
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import json
from collections import OrderedDict

# ---------------------------
# Configuration
# ---------------------------
# This finds the directory where app.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pt")
META_PATH = os.path.join(BASE_DIR, "meta.json")
IMG_SIZE = 224

# ---------------------------
# Model and Transformation Setup
# ---------------------------

def load_model_and_meta(model_path, meta_path):
    """Loads the trained model, class map, and input size from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file not found at: {meta_path}")

    # Load metadata
    with open(meta_path, 'r') as f:
        meta = json.load(f)
        # Ensure keys are integers
        idx_to_class = {int(k): v for k, v in meta['idx_to_class'].items()}

    # 1. Initialize ResNet-18
    model = models.resnet18(weights=None) # No need for ImageNet weights, we are loading ours
    num_ftrs = model.fc.in_features
    
    # 2. Re-create the classifier head to match main.py
    # main.py uses: nn.Sequential(nn.Dropout(0.2), nn.Linear(in_feats, num_classes))
    model.fc = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(num_ftrs, len(idx_to_class))
    )
    
    # 3. Load the state dictionary
    state_dict = torch.load(model_path, map_location='cpu')
    
    # Apply the state dict
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        print(f"Standard load failed, attempting manual key mapping... Error: {e}")
        # If there is still a mismatch, we manually map keys
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            # Strips potential 'module.' prefix if trained with DataParallel
            name = k.replace('module.', '') 
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict, strict=False)

    model.eval()
    print("Model loaded successfully!")
    return model, idx_to_class

# Standard normalization for ResNet-18
data_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- 1. Global Initialization ---
model = None
idx_to_class = {0: "fake", 1: "real"}

try:
    model, idx_to_class = load_model_and_meta(MODEL_PATH, META_PATH)
except Exception as e:
    print(f"FATAL ERROR: {e}")

# --- 2. The Prediction Function ---

def classify_image(input_image):
    if model is None:
        return {"Model Load Error": 1.0}
    
    if input_image is None:
        return {"No Image": 1.0}

    # 1. Preprocess
    image_tensor = data_transform(input_image).unsqueeze(0)

    # 2. Inference
    with torch.no_grad():
        logits = model(image_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        
    # 3. Format result
    confidences = {}
    for i, prob in enumerate(probabilities):
        label = idx_to_class.get(i, f"Class_{i}")
        confidences[label] = float(prob.item())
        
    return confidences

# --- 3. Gradio Interface ---

iface = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="pil", label="Upload Face Image"),
    outputs=gr.Label(num_top_classes=2, label="Result"),
    title="Deepfake Image Detector",
    description="ResNet-18 Binary Classifier (Real vs Fake)",
    theme="huggingface" # Optional: cleaner look
)

if __name__ == "__main__":
    # Launch on local network
    iface.launch(server_name="127.0.0.1", server_port=7860)