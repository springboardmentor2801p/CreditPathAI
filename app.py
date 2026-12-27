import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from recommendation_engine import model, prepare_input, risk_scoring_engine

app = FastAPI(title="CreditPath AI Risk Scoring API")

# The production UI is served from this app (same origin), so CORS is off unless
# another origin is listed, e.g. CORS_ORIGINS=https://a.example,https://b.example
cors_origins = [o for o in os.getenv("CORS_ORIGINS", "").split(",") if o]
if cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

Grade = Literal[
    "A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3",
    "D1", "D2", "D3", "E1", "E2", "E3",
]


# Input structure. The Literal values are the categories the model was trained on;
# anything else would make the encoders raise.
class BorrowerInput(BaseModel):
    purpose: Literal[
        "auto", "business", "debtconsolidation", "education",
        "healthcare", "homeimprovement", "other",
    ]
    isJointApplication: float = Field(ge=0, le=1)
    loanAmount: float = Field(gt=0, allow_inf_nan=False)
    term: Literal["36 months", "48 months", "60 months"]
    interestRate: float = Field(ge=0, le=100)
    monthlyPayment: int = Field(ge=0)
    grade: Grade
    residentialState: str = Field(pattern=r"^[A-Za-z]{2}$")
    yearsEmployment: Literal["< 1 year", "1 year", "2-5 years", "6-9 years", "10+ years"]
    homeOwnership: Literal["mortgage", "own", "rent"]
    annualIncome: int = Field(ge=0)
    incomeVerified: int = Field(ge=0, le=1)
    dtiRatio: float = Field(ge=0, allow_inf_nan=False)
    lengthCreditHistory: int = Field(ge=0)
    numTotalCreditLines: int = Field(ge=0)
    numOpenCreditLines: float = Field(ge=0, allow_inf_nan=False)
    numOpenCreditLines1Year: int = Field(ge=0)
    revolvingBalance: int = Field(ge=0)
    revolvingUtilizationRate: float = Field(ge=0, allow_inf_nan=False)
    numDerogatoryRec: int = Field(ge=0)
    numDelinquency2Years: int = Field(ge=0)
    numChargeoff1year: int = Field(ge=0)
    numInquiries6Mon: int = Field(ge=0)

    @field_validator("residentialState")
    @classmethod
    def uppercase_state(cls, value: str) -> str:
        return value.upper()


@app.get("/health")
def health():
    return {"status": "ok"}


# API endpoint
@app.post("/risk-score")
def get_risk_score(data: BorrowerInput):
    input_df = prepare_input(data.model_dump())
    return risk_scoring_engine(input_df, model)


# Built React UI (present in the Docker image). Mounted last so API routes win.
static_dir = Path(os.getenv("STATIC_DIR", Path(__file__).parent / "static"))
if static_dir.is_dir():
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="ui")
