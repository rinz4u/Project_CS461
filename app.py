import logging
import os
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field


logger = logging.getLogger("cs461.churn_api")
DEVICE = torch.device("cpu")
MODEL_PATH = Path(
    os.getenv("CHURN_MODEL_PATH", str(Path(__file__).with_name("churn_model.pth")))
).expanduser().resolve()


class ChurnMLP(nn.Module):
    def __init__(self, input_dim: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def load_model() -> ChurnMLP | None:
    if not MODEL_PATH.is_file():
        logger.warning(
            "Trained model checkpoint not found at %s; predictions are disabled.",
            MODEL_PATH,
        )
        return None

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    if isinstance(checkpoint, dict):
        checkpoint = checkpoint.get(
            "state_dict", checkpoint.get("model_state_dict", checkpoint)
        )
    if not isinstance(checkpoint, dict):
        raise TypeError("Model checkpoint must contain a PyTorch state dictionary.")

    loaded_model = ChurnMLP(input_dim=10).to(DEVICE)
    loaded_model.load_state_dict(checkpoint, strict=True)
    loaded_model.eval()
    logger.info("Loaded trained model weights from %s.", MODEL_PATH)
    return loaded_model


model = load_model()
app = FastAPI(title="CS461 Telco Churn Prediction API")

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "null,http://127.0.0.1:5500,http://localhost:5500",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class CustomerInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    tenure: int = Field(ge=1, le=72)
    contract: Literal[1, 12, 24]
    internet: Literal["fiber", "dsl", "none"]
    monthly: float = Field(ge=0, le=10000)
    total: float = Field(ge=0, le=1000000)
    support: bool
    security: bool
    payment: Literal["paperless", "automatic"]


def preprocess_features(data: CustomerInput) -> torch.Tensor:
    """Map UI values to the assumed 10-feature model input order.

    Training-time preprocessing must use this same order and scaling. Replace
    this function if the trained model used a fitted scaler or different units.
    """
    tenure_norm = min(data.tenure / 72.0, 1.0)
    monthly_norm = min(data.monthly / 1000.0, 1.0)
    total_norm = min(data.total / 50000.0, 1.0)

    features = [
        1.0 - tenure_norm,
        monthly_norm,
        1.0 - total_norm,
        1.0 if data.contract == 1 else 0.0,
        0.4 if data.contract == 12 else 0.0,
        1.0 if data.internet == "fiber" else 0.0,
        0.4 if data.internet == "dsl" else 0.0,
        0.0 if data.support else 1.0,
        0.0 if data.security else 1.0,
        0.0 if data.payment == "automatic" else 1.0,
    ]
    return torch.tensor([features], dtype=torch.float32, device=DEVICE)


@app.get("/health")
def health() -> dict[str, str | bool]:
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_type": "neural_network" if model is not None else "unavailable",
    }


@app.post("/predict")
def predict_churn(data: CustomerInput) -> dict[str, object]:
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Trained model checkpoint is unavailable. Set CHURN_MODEL_PATH "
                "or place churn_model.pth beside app.py."
            ),
        )

    features = preprocess_features(data)
    with torch.inference_mode():
        probability = torch.sigmoid(model(features)).item()

    risk_score = int(round(probability * 100))
    tenure_pct = max(14, int(round((1.0 - min(data.tenure / 72.0, 1.0)) * 90)))
    contract_pct = 85 if data.contract == 1 else 48 if data.contract == 12 else 18
    internet_pct = 68 if data.internet == "fiber" else 38 if data.internet == "dsl" else 15
    charge_pct = min(92, max(18, int(round((data.monthly / 800.0) * 85))))

    return {
        "model_type": "neural_network",
        "probability": round(probability, 4),
        "risk_score": risk_score,
        "signals": {
            "tenure": {
                "label": f"Tenure ({data.tenure} months)",
                "pct": tenure_pct,
                "level": "High" if data.tenure < 12 else "Medium" if data.tenure < 24 else "Low",
            },
            "contract": {
                "label": (
                    "Month-to-month"
                    if data.contract == 1
                    else "One-year contract"
                    if data.contract == 12
                    else "Two-year contract"
                ),
                "pct": contract_pct,
                "level": (
                    "High"
                    if data.contract == 1
                    else "Medium"
                    if data.contract == 12
                    else "Low"
                ),
            },
            "internet": {
                "label": (
                    "Fiber optic"
                    if data.internet == "fiber"
                    else "DSL service"
                    if data.internet == "dsl"
                    else "No internet"
                ),
                "pct": internet_pct,
                "level": "Medium" if data.internet == "fiber" else "Low",
            },
            "charges": {
                "label": f"Monthly ฿{int(data.monthly):,}",
                "pct": charge_pct,
                "level": (
                    "High"
                    if data.monthly >= 500
                    else "Medium"
                    if data.monthly >= 350
                    else "Low"
                ),
            },
        },
    }
