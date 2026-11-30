"""
CSL236 End-Term Project: Credit Approval Prediction API
FastAPI Service with Pydantic Request Validation, Serving UI, and Prediction Logging
The NorthCap University
Authors: Srishti Sarkar (24csu351), Ekam Khatri (24csu335), Akshit Sharma (24csu363)
"""

import os
import time
import json
import joblib
import pandas as pd
from datetime import datetime, timezone
from typing import Literal, List, Dict, Any
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Stage 3: Model Serialization & Single Startup Loading
# Load model ONCE outside the request handler to avoid latency and memory leaks.
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.joblib")
LOG_FILE_PATH = os.path.join(BASE_DIR, "data", "prediction_logs.jsonl")

if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"Model file not found at {MODEL_PATH}. Run train.py first!")

MODEL_PIPELINE = joblib.load(MODEL_PATH)
APP_START_TIME = time.time()

# ---------------------------------------------------------------------------
# Mandatory Data Contract: Strict Pydantic Schema
# Every rule from the Data Contract table is enforced here.
# Invalid types or out-of-range inputs trigger HTTP 422 Unprocessable Entity.
# ---------------------------------------------------------------------------
class CreditApplicationRequest(BaseModel):
    person_age: int = Field(
        ..., ge=18, le=100,
        description="Applicant age in years (Range: 18 - 100)"
    )
    person_income: float = Field(
        ..., ge=1000.0, le=10000000.0,
        description="Annual income in USD (Range: >= 1,000)"
    )
    person_home_ownership: Literal['RENT', 'MORTGAGE', 'OWN', 'OTHER'] = Field(
        ..., description="Housing status (RENT, MORTGAGE, OWN, OTHER)"
    )
    person_emp_length: float = Field(
        ..., ge=0.0, le=60.0,
        description="Years of continuous employment (Range: 0 - 60)"
    )
    loan_intent: Literal['EDUCATION', 'MEDICAL', 'VENTURE', 'PERSONAL', 'HOMEIMPROVEMENT', 'DEBTCONSOLIDATION'] = Field(
        ..., description="Stated loan purpose"
    )
    loan_grade: Literal['A', 'B', 'C', 'D', 'E', 'F'] = Field(
        ..., description="Credit grade tier assigned by underwriting (A to F)"
    )
    loan_amnt: float = Field(
        ..., ge=500.0, le=100000.0,
        description="Requested principal loan amount (Range: 500 - 100,000)"
    )
    loan_int_rate: float = Field(
        ..., ge=1.0, le=40.0,
        description="Interest rate percentage (Range: 1.0 - 40.0%)"
    )
    loan_percent_income: float = Field(
        ..., ge=0.01, le=1.50,
        description="Debt-to-income ratio (Range: 0.01 - 1.50)"
    )
    cb_person_default_on_file: Literal['Y', 'N'] = Field(
        ..., description="Historical credit bureau default flag ('Y' or 'N')"
    )
    cb_person_cred_hist_length: int = Field(
        ..., ge=0, le=50,
        description="Credit bureau history length in years (Range: 0 - 50)"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "person_age": 30,
                "person_income": 75000.0,
                "person_home_ownership": "MORTGAGE",
                "person_emp_length": 6.0,
                "loan_intent": "HOMEIMPROVEMENT",
                "loan_grade": "B",
                "loan_amnt": 12000.0,
                "loan_int_rate": 9.5,
                "loan_percent_income": 0.16,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 8
            }
        }
    }

class PredictionResponse(BaseModel):
    decision: str
    prediction_label: int
    default_probability: float
    approval_confidence: float
    risk_level: str
    rule_based_tips: List[str]
    model_version: str
    timestamp: str

# ---------------------------------------------------------------------------
# FastAPI Application Initialization
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Credit Approval & Risk Prediction Service",
    description="CSL236 End-Term Project Production API for Automated Credit Approval & Underwriting Risk Assessment.",
    version="1.0.0"
)

# Mount static directory for serving UI assets
static_dir = os.path.join(BASE_DIR, "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

def generate_underwriting_tips(data: CreditApplicationRequest, default_prob: float) -> List[str]:
    """Generates 2-3 domain-justified financial advisory tips for the applicant."""
    tips = []
    
    # Tip 1: Debt-to-income ratio (loan_percent_income)
    if data.loan_percent_income > 0.35:
        tips.append(
            f"High Debt-to-Income ({data.loan_percent_income*100:.1f}%): Your loan amount exceeds 35% of your annual income. "
            "Underwriters strongly prefer ratios under 30%. Consider reducing your requested loan amount to lower default risk."
        )
    elif data.loan_percent_income < 0.20:
        tips.append(
            f"Strong Debt Burden Management ({data.loan_percent_income*100:.1f}%): Your requested loan represents a prudent fraction "
            "of annual earnings, significantly bolstering repayment stability."
        )
    else:
        tips.append(
            f"Moderate Debt-to-Income ({data.loan_percent_income*100:.1f}%): Keeping additional revolving debt low will help maintain your rating."
        )

    # Tip 2: Credit Grade and Interest Rate
    if data.loan_grade in ['D', 'E', 'F'] or data.loan_int_rate > 14.5:
        tips.append(
            f"Elevated Credit Tier Risk (Grade {data.loan_grade}, Rate {data.loan_int_rate:.1f}%): "
            "Pledging an asset as collateral or applying with a creditworthy co-signer can improve your loan grade and reduce interest rates."
        )
    else:
        tips.append(
            f"Prime Credit Rating (Grade {data.loan_grade}, Rate {data.loan_int_rate:.1f}%): "
            "You qualify for competitive interest rates and premium credit terms."
        )

    # Tip 3: Historical Credit Bureau Default
    if data.cb_person_default_on_file == 'Y':
        tips.append(
            "Historical Bureau Default Detected: A past default strongly penalizes approval odds. "
            "Maintaining 12+ months of timely utility and credit card payments will help rebuild your score."
        )
    else:
        tips.append(
            "Clean Repayment History: Zero historical defaults on bureau file serves as a strong positive underwriting signal."
        )

    return tips[:3]

def log_prediction(request_dict: Dict[str, Any], response_dict: Dict[str, Any]):
    """Logs prediction input and response to a JSONL file for data drift monitoring (Stage 8)."""
    try:
        os.makedirs(os.path.dirname(LOG_FILE_PATH), exist_ok=True)
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "inputs": request_dict,
            "outputs": response_dict
        }
        with open(LOG_FILE_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")
    except Exception as e:
        print(f"[Warning] Failed to write prediction log: {e}")

# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.get("/health", status_code=status.HTTP_200_OK, tags=["System"])
def health_check():
    """Health check endpoint required by Stage 4 & Stage 5."""
    uptime_sec = round(time.time() - APP_START_TIME, 2)
    return {
        "status": "healthy",
        "service": "credit-approval-predictor",
        "version": "1.0.0",
        "model_loaded": MODEL_PIPELINE is not None,
        "uptime_seconds": uptime_sec
    }

@app.get("/", response_class=HTMLResponse, tags=["UI"])
def serve_ui():
    """Serves the front-end user interface at root /."""
    index_path = os.path.join(static_dir, "index.html")
    if not os.path.exists(index_path):
        return HTMLResponse(
            content="<h1>Credit Approval System</h1><p>index.html not found. Check static/ directory.</p>",
            status_code=500
        )
    with open(index_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content, status_code=200)

@app.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK, tags=["Inference"])
def predict_credit_approval(application: CreditApplicationRequest):
    """
    Evaluates a loan application and predicts approval decision along with default risk
    and rule-based financial advice.
    """
    input_dict = application.model_dump()
    input_df = pd.DataFrame([input_dict])

    try:
        pred_label = int(MODEL_PIPELINE.predict(input_df)[0])
        probabilities = MODEL_PIPELINE.predict_proba(input_df)[0]
        # In our model: 0 = Approved / Low Risk, 1 = Default / Rejected
        default_prob = float(probabilities[1])
        approval_confidence = float(probabilities[0] if pred_label == 0 else probabilities[1])

        decision = "APPROVED" if pred_label == 0 else "REJECTED (HIGH RISK)"
        risk_level = "LOW" if default_prob < 0.25 else ("MODERATE" if default_prob < 0.50 else "HIGH")

        tips = generate_underwriting_tips(application, default_prob)

        response_payload = {
            "decision": decision,
            "prediction_label": pred_label,
            "default_probability": round(default_prob, 4),
            "approval_confidence": round(approval_confidence, 4),
            "risk_level": risk_level,
            "rule_based_tips": tips,
            "model_version": "1.0.0",
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

        # Stage 8: Log prediction input for monitoring and drift detection
        log_prediction(input_dict, response_payload)

        return response_payload

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
