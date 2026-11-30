"""
CSL236 Automated Pytest Suite
Tests for Health Check, UI Loading, Domain-Logic Verification, and 422 Boundary Validation.
"""

import pytest
import sys
import os
from fastapi.testclient import TestClient

# Add project root to sys.path so app can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import app

client = TestClient(app)

def test_health_check():
    """Stage 5 - Test 1: Verify /health endpoint returns 200 and healthy status."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "credit-approval-predictor"
    assert data["model_loaded"] is True
    assert "uptime_seconds" in data

def test_ui_loads():
    """Stage 5 - Test 2: Verify root UI / loads HTML content successfully."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Credit Approval & Underwriting AI" in response.text
    assert "Applicant Underwriting Form" in response.text

def test_domain_logic_underwriting_sensibility():
    """
    Stage 5 - Test 3: Domain-Logic Verification.
    A financially strong candidate (high income, low loan, Grade A, no past default)
    MUST receive a significantly lower default probability than a financially weak candidate
    (low income, high loan, Grade F, past default on file).
    """
    strong_applicant = {
        "person_age": 38,
        "person_income": 125000.0,
        "person_home_ownership": "MORTGAGE",
        "person_emp_length": 11.0,
        "loan_intent": "HOMEIMPROVEMENT",
        "loan_grade": "A",
        "loan_amnt": 10000.0,
        "loan_int_rate": 6.2,
        "loan_percent_income": 0.08,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 14
    }

    weak_applicant = {
        "person_age": 22,
        "person_income": 20000.0,
        "person_home_ownership": "RENT",
        "person_emp_length": 0.5,
        "loan_intent": "DEBTCONSOLIDATION",
        "loan_grade": "F",
        "loan_amnt": 14000.0,
        "loan_int_rate": 21.5,
        "loan_percent_income": 0.70,
        "cb_person_default_on_file": "Y",
        "cb_person_cred_hist_length": 1
    }

    res_strong = client.post("/predict", json=strong_applicant)
    res_weak = client.post("/predict", json=weak_applicant)

    assert res_strong.status_code == 200
    assert res_weak.status_code == 200

    strong_data = res_strong.json()
    weak_data = res_weak.json()

    # Core domain assertion: Strong applicant must have strictly lower default risk
    assert strong_data["default_probability"] < weak_data["default_probability"], (
        f"Domain logic violation! Strong applicant risk ({strong_data['default_probability']}) "
        f"not lower than weak applicant risk ({weak_data['default_probability']})"
    )

    # Strong applicant must be Approved
    assert strong_data["decision"] == "APPROVED"
    assert strong_data["prediction_label"] == 0

    # Weak applicant must have elevated risk or rejection
    assert weak_data["risk_level"] in ["MODERATE", "HIGH"]
    assert len(strong_data["rule_based_tips"]) >= 2
    assert len(weak_data["rule_based_tips"]) >= 2

def test_boundary_underage_applicant_returns_422():
    """Stage 5 - Test 4: Boundary validation - Age under 18 must trigger HTTP 422."""
    underage_payload = {
        "person_age": 16,  # Invalid: ge=18 constraint violated
        "person_income": 50000.0,
        "person_home_ownership": "RENT",
        "person_emp_length": 1.0,
        "loan_intent": "PERSONAL",
        "loan_grade": "B",
        "loan_amnt": 5000.0,
        "loan_int_rate": 10.0,
        "loan_percent_income": 0.10,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 1
    }
    response = client.post("/predict", json=underage_payload)
    assert response.status_code == 422
    err_body = response.json()
    assert "detail" in err_body
    assert any("person_age" in str(loc) for loc in err_body["detail"])

def test_boundary_negative_income_returns_422():
    """Stage 5 - Test 5: Boundary validation - Negative income must trigger HTTP 422."""
    invalid_income_payload = {
        "person_age": 28,
        "person_income": -12000.0,  # Invalid: ge=1000.0 constraint violated
        "person_home_ownership": "OWN",
        "person_emp_length": 3.0,
        "loan_intent": "VENTURE",
        "loan_grade": "A",
        "loan_amnt": 5000.0,
        "loan_int_rate": 8.0,
        "loan_percent_income": 0.10,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 5
    }
    response = client.post("/predict", json=invalid_income_payload)
    assert response.status_code == 422
    err_body = response.json()
    assert any("person_income" in str(loc) for loc in err_body["detail"])

def test_boundary_invalid_categorical_intent_returns_422():
    """Stage 5 - Test 6: Boundary validation - Invalid categorical value returns 422."""
    invalid_intent_payload = {
        "person_age": 30,
        "person_income": 60000.0,
        "person_home_ownership": "RENT",
        "person_emp_length": 4.0,
        "loan_intent": "GAMBLING_CRYPTO",  # Invalid enum value
        "loan_grade": "B",
        "loan_amnt": 10000.0,
        "loan_int_rate": 10.5,
        "loan_percent_income": 0.16,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 6
    }
    response = client.post("/predict", json=invalid_intent_payload)
    assert response.status_code == 422
    err_body = response.json()
    assert any("loan_intent" in str(loc) for loc in err_body["detail"])
