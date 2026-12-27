import pytest
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

PAYLOAD = {
    "purpose": "debtconsolidation", "isJointApplication": 0, "loanAmount": 25190,
    "term": "60 months", "interestRate": 6.25, "monthlyPayment": 490, "grade": "E3",
    "residentialState": "NM", "yearsEmployment": "10+ years", "homeOwnership": "rent",
    "annualIncome": 56471, "incomeVerified": 1, "dtiRatio": 16.8,
    "lengthCreditHistory": 6, "numTotalCreditLines": 11, "numOpenCreditLines": 9,
    "numOpenCreditLines1Year": 6, "revolvingBalance": 14301,
    "revolvingUtilizationRate": 49.02, "numDerogatoryRec": 0,
    "numDelinquency2Years": 19, "numChargeoff1year": 10, "numInquiries6Mon": 0,
}


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_risk_score():
    body = client.post("/risk-score", json=PAYLOAD).json()
    assert 0 <= body["default_probability"] <= 1
    assert body["expected_loss"] == pytest.approx(
        body["default_probability"] * PAYLOAD["loanAmount"]
    )
    assert body["decision_plan"]["priority"] == "Low"


@pytest.mark.parametrize("field,value", [
    ("yearsEmployment", "< 1 year"), ("yearsEmployment", "2-5 years"),
    ("term", "48 months"), ("purpose", "other"), ("grade", "A1"),
    ("residentialState", "zz"),
])
def test_accepts_known_values(field, value):
    assert client.post("/risk-score", json={**PAYLOAD, field: value}).status_code == 200


@pytest.mark.parametrize("field,value", [
    ("yearsEmployment", "5 years"), ("grade", "F1"), ("purpose", "creditcard"),
    ("loanAmount", -1), ("residentialState", ""),
])
def test_rejects_bad_values(field, value):
    assert client.post("/risk-score", json={**PAYLOAD, field: value}).status_code == 422
