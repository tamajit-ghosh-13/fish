import io
import os

import albumentations as A
import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from albumentations.pytorch import ToTensorV2
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

from grad_cam import GradCAM
from my_base64 import image_to_base64

matplotlib.use("Agg")

app = FastAPI(title="Fish Freshness Classifier")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.efficientnet_b0(weights="DEFAULT")
num_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_features, 4)

MODEL_PATH = os.getenv("MODEL_PATH", "../model/fish_model_best.pth")
try:
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print("Model loaded successfully")
except Exception:
    print("Model not found. Using untrained weights.")

model.to(device)
model.eval()
grad_cam = GradCAM(model, model.features[-1])

transform = A.Compose(
    [
        A.Resize(224, 224),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ]
)

class_names = ["eye_fresh", "eye_stale", "gill_fresh", "gill_stale"]

raw_origins = os.getenv("CORS_ORIGINS", "http://localhost:3000")
allow_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "message": "Fish Freshness Classifier API",
        "endpoints": {
            "POST /predict": "Upload image and get prediction",
            "POST /predict-with-heatmap": "Upload image and get prediction + Grad-CAM",
        },
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image_array = np.array(image)
        augmented = transform(image=image_array)
        img_tensor = augmented["image"].unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0, predicted_class].item()

        return {
            "freshness": class_names[predicted_class],
            "confidence": round(confidence, 4),
            "probabilities": {
                "eye_fresh": round(probabilities[0, 0].item(), 4),
                "eye_stale": round(probabilities[0, 1].item(), 4),
                "gill_fresh": round(probabilities[0, 2].item(), 4),
                "gill_stale": round(probabilities[0, 3].item(), 4),
            },
        }
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})


@app.post("/predict-with-heatmap")
async def predict_with_heatmap(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        img_array = np.array(image)
        image_resized = cv2.resize(img_array, (224, 224))

        augmented = transform(image=img_array)
        img_tensor = augmented["image"].unsqueeze(0).to(device)

        outputs = model(img_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0, predicted_class].item()

        heatmap = grad_cam.generate_heatmap(img_tensor, target_class=predicted_class)
        heatmap_resized = cv2.resize(heatmap, (224, 224))
        heatmap_normalized = (heatmap_resized * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_normalized, cv2.COLORMAP_HOT)
        heatmap_colored_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(image_resized, 0.6, heatmap_colored_rgb, 0.4, 0)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(image_resized)
        axes[0].set_title("Original Image")
        axes[0].axis("off")
        axes[1].imshow(heatmap, cmap="hot")
        axes[1].set_title("Grad-CAM Heatmap")
        axes[1].axis("off")
        axes[2].imshow(overlay)
        axes[2].set_title(f"Overlay - {class_names[predicted_class]} ({confidence:.2%})")
        axes[2].axis("off")

        save_path = os.path.join(os.path.dirname(__file__), "heatmap_result.png")
        plt.tight_layout()
        plt.savefig(save_path, format="png", dpi=300, bbox_inches="tight")
        plt.close()
        base64_image = image_to_base64(save_path)

        return {
            "freshness": class_names[predicted_class],
            "confidence": round(confidence, 4),
            "probabilities": {
                "eye_fresh": round(probabilities[0, 0].item(), 4),
                "eye_stale": round(probabilities[0, 1].item(), 4),
                "gill_fresh": round(probabilities[0, 2].item(), 4),
                "gill_stale": round(probabilities[0, 3].item(), 4),
            },
            "heatmap_image": base64_image,
        }
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
