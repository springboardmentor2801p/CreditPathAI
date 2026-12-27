# expected_loss_engine.py
import os
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).parent / "models" / "model_pipeline.pkl"))
def risk_scoring_engine(input_data, model):
    """
    Calculate expected loss for a loan and determine recovery strategy.

    Parameters
    ----------
    input_data : pandas.DataFrame or dict-like
        Input data containing borrower features including 'loan_amount'.
    model : trained ML model
        Model that supports predict_proba().

    Returns
    -------
    dict
        Dictionary containing default probability, expected loss,
        and recommended recovery decision plan.
    """

    # Step 1: Predict probability of default
    prob = 1 - model.predict_proba(input_data)[0][1]

    # Step 2: Get loan exposure
    loan_amount = input_data["loanAmount"].iloc[0]

    # Step 3: Calculate expected loss
    expected_loss = prob * loan_amount

    # Step 4: Decide recovery strategy based on expected loss
    if expected_loss < 50000:
        decision = {
            "priority": "Low",
            "assigned_team": "Automated System",
            "recovery_channel": "Email + SMS Reminder",
            "follow_up_frequency": "Once in 15 days",
            "legal_action": False
        }

    elif expected_loss < 200000:
        decision = {
            "priority": "Medium",
            "assigned_team": "Call Center Agent",
            "recovery_channel": "Phone Call + EMI Restructure Offer",
            "follow_up_frequency": "Weekly",
            "legal_action": False
        }

    elif expected_loss < 500000:
        decision = {
            "priority": "High",
            "assigned_team": "Dedicated Recovery Officer",
            "recovery_channel": "Direct Call + Field Visit",
            "follow_up_frequency": "Every 5 days",
            "legal_action": False
        }

    else:
        decision = {
            "priority": "Critical",
            "assigned_team": "Senior Recovery & Legal Team",
            "recovery_channel": "Legal Notice + Field Investigation",
            "follow_up_frequency": "Every 3 days",
            "legal_action": True
        }

    return {
        "default_probability": float(prob),
        "expected_loss": float(expected_loss),
        "decision_plan": decision
    }

def prepare_input(input_dict):
    df = pd.DataFrame([input_dict])
    return df


model = joblib.load(MODEL_PATH)
