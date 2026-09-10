import numpy as np
import cv2
import torch
import torch.nn.functional as F
import streamlit as st

from model import BrainTumorCNN, CLASS_NAMES, IMG_SIZE

torch.set_num_threads(1)

@st.cache_resource(show_spinner=False)
def load_model(weights_path: str = "brain_tumor_detector.pt"):
    model = BrainTumorCNN()
    state = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model

def preprocess(image_array: np.ndarray) -> torch.Tensor:
    img = image_array
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
    return torch.from_numpy(img)[None, None, :, :]

def predict(model, x: torch.Tensor):
    with torch.inference_mode():
        probs = F.softmax(model(x), dim=1)[0].numpy()
    idx = int(probs.argmax())
    return CLASS_NAMES[idx], float(probs[idx]), probs

def get_gradcam(model, x: torch.Tensor, class_idx: int) -> np.ndarray:
    acts = {}
    layer = model.gradcam_target_layer()
    handle = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("v", o))
    try:
        model.zero_grad(set_to_none=True)
        out = model(x)
        score = out[0, class_idx]
        grads = torch.autograd.grad(score, acts["v"])[0]
        a = acts["v"].detach()[0]
        g = grads.detach()[0]
        weights = g.mean(dim=(1, 2))
        cam = F.relu((weights[:, None, None] * a).sum(0)).cpu().numpy()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    cam = cam - cam.min()
    if cam.max() > 1e-8:
        cam = cam / cam.max()
    cam = cv2.resize(cam.astype(np.float32), (IMG_SIZE, IMG_SIZE))
    colored = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

def overlay_gradcam(gray_norm: np.ndarray, heatmap_rgb: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    base = cv2.cvtColor(np.uint8(gray_norm * 255), cv2.COLOR_GRAY2RGB)
    return cv2.addWeighted(base, 1 - alpha, heatmap_rgb, alpha, 0)
