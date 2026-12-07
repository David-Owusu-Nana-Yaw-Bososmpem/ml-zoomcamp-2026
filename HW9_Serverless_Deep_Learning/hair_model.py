"""Shared preprocessing and ONNX inference for local and Lambda execution."""
from pathlib import Path
from io import BytesIO
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_PATH = Path(__file__).with_name("hair_classifier_v1.onnx")
SAMPLE_URL = (
    "https://habrastorage.org/webt/yf/_d/ok/"
    "yf_dokzqy3vcritme8ggnzqlvwa.jpeg"
)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def download_image(url: str) -> Image.Image:
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=30) as response:
        return Image.open(BytesIO(response.read())).convert("RGB")

def prepare_image(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize((200, 200), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - MEAN) / STD
    return np.transpose(array, (2, 0, 1))[None, ...].astype(np.float32)

_SESSION = None

def get_session():
    global _SESSION
    if _SESSION is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Missing {MODEL_PATH.name}. Run python download_assets.py first."
            )
        _SESSION = ort.InferenceSession(
            str(MODEL_PATH), providers=["CPUExecutionProvider"]
        )
    return _SESSION

def predict_image(image: Image.Image) -> float:
    session = get_session()
    tensor = prepare_image(image)
    result = session.run(["output"], {"input": tensor})[0]
    return float(np.asarray(result).reshape(-1)[0])

def predict_url(image_url: str) -> float:
    return predict_image(download_image(image_url))
