import React, { useState } from "react";
import { getRiskScore } from "../services/api";

const GRADES = ["A", "B", "C", "D", "E"].flatMap((letter) =>
  [1, 2, 3].map((n) => `${letter}${n}`)
);

function BorrowerForm({ setResult }) {
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const [formData, setFormData] = useState({
    purpose: "debtconsolidation",
    isJointApplication: 0,
    loanAmount: "",
    term: "36 months",
    interestRate: "",
    monthlyPayment: "",
    grade: "A1",
    residentialState: "CA",
    yearsEmployment: "1 year",
    homeOwnership: "rent",
    annualIncome: "",
    incomeVerified: 0,
    dtiRatio: "",
    lengthCreditHistory: "",
    numTotalCreditLines: "",
    numOpenCreditLines: "",
    numOpenCreditLines1Year: "",
    revolvingBalance: "",
    revolvingUtilizationRate: "",
    numDerogatoryRec: "",
    numDelinquency2Years: "",
    numChargeoff1year: "",
    numInquiries6Mon: ""
  });

  const handleChange = (e) => {
    setFormData({
      ...formData,
      [e.target.name]: e.target.value
    });
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const response = await getRiskScore(formData);
      setResult(response.data);
    } catch (err) {
      const detail = err.response?.data?.detail;
      setResult(null);
      setError(
        Array.isArray(detail)
          ? detail.map((d) => `${d.loc.at(-1)}: ${d.msg}`).join("; ")
          : "Could not reach the scoring service. Please try again."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <form onSubmit={handleSubmit}>

      {/* Borrower Information */}
      <div className="form-section">
        <h2>Borrower Information</h2>

        <div className="grid">

          <div className="field">
            <label>Purpose</label>
            <select name="purpose" onChange={handleChange}>
              <option value="debtconsolidation">Debt Consolidation</option>
              <option value="homeimprovement">Home Improvement</option>
              <option value="business">Business</option>
              <option value="auto">Auto</option>
              <option value="healthcare">Healthcare</option>
              <option value="education">Education</option>
              <option value="other">Other</option>
            </select>
          </div>

          <div className="field">
            <label>Joint Application</label>
            <select name="isJointApplication" onChange={handleChange}>
              <option value={0}>No</option>
              <option value={1}>Yes</option>
            </select>
          </div>

          <div className="field">
            <label>State</label>
            <input name="residentialState" value={formData.residentialState} onChange={handleChange} maxLength={2} pattern="[A-Za-z]{2}" required/>
          </div>

          <div className="field">
            <label>Years Employment</label>
            <select name="yearsEmployment" value={formData.yearsEmployment} onChange={handleChange}>
              <option value="< 1 year">&lt; 1 year</option>
              <option value="1 year">1 year</option>
              <option value="2-5 years">2-5 years</option>
              <option value="6-9 years">6-9 years</option>
              <option value="10+ years">10+ years</option>
            </select>
          </div>

          <div className="field">
            <label>Home Ownership</label>
            <select name="homeOwnership" onChange={handleChange}>
              <option value="rent">Rent</option>
              <option value="mortgage">Mortgage</option>
              <option value="own">Own</option>
            </select>
          </div>

          <div className="field">
            <label>Annual Income</label>
            <input type="number" name="annualIncome" min="0" step="1" onChange={handleChange} required/>
          </div>

          <div className="field">
            <label>Income Verified</label>
            <select name="incomeVerified" onChange={handleChange}>
              <option value={0}>No</option>
              <option value={1}>Yes</option>
            </select>
          </div>

        </div>
      </div>

      {/* Loan Information */}
      <div className="form-section">
        <h2>Loan Information</h2>

        <div className="grid">

          <div className="field">
            <label>Loan Amount</label>
            <input type="number" name="loanAmount" min="1" step="any" onChange={handleChange} required/>
          </div>

          <div className="field">
            <label>Term</label>
            <select name="term" onChange={handleChange}>
              <option value="36 months">36 months</option>
              <option value="48 months">48 months</option>
              <option value="60 months">60 months</option>
            </select>
          </div>

          <div className="field">
            <label>Interest Rate</label>
            <input type="number" name="interestRate" min="0" step="any" onChange={handleChange} required/>
          </div>

          <div className="field">
            <label>Monthly Payment</label>
            <input type="number" name="monthlyPayment" min="0" step="1" onChange={handleChange} required/>
          </div>

          <div className="field">
            <label>Grade</label>
            <select name="grade" onChange={handleChange}>
              {GRADES.map((grade) => (
                <option key={grade} value={grade}>{grade}</option>
              ))}
            </select>
          </div>

        </div>
      </div>

      {/* Credit Behaviour */}
      <div className="form-section">
        <h2>Credit Behaviour</h2>

        <div className="grid">

          <div className="field">
            <label>DTI Ratio</label>
            <input type="number" name="dtiRatio" min="0" step="any" onChange={handleChange} required/>
          </div>

          <div className="field">
            <label>Credit History Length</label>
            <input type="number" name="lengthCreditHistory" min="0" step="1" onChange={handleChange} required/>
          </div>

          <div className="field">
            <label>Total Credit Lines</label>
            <input type="number" name="numTotalCreditLines" min="0" step="1" onChange={handleChange} required/>
          </div>

          <div className="field">
            <label>Open Credit Lines</label>
            <input type="number" name="numOpenCreditLines" min="0" step="1" onChange={handleChange} required/>
          </div>

          <div className="field">
            <label>Open Credit Lines (1yr)</label>
            <input type="number" name="numOpenCreditLines1Year" min="0" step="1" onChange={handleChange} required/>
          </div>

          <div className="field">
            <label>Revolving Balance</label>
            <input type="number" name="revolvingBalance" min="0" step="1" onChange={handleChange} required/>
          </div>

          <div className="field">
            <label>Revolving Utilization</label>
            <input type="number" name="revolvingUtilizationRate" min="0" step="any" onChange={handleChange} required/>
          </div>

          <div className="field">
            <label>Derogatory Records</label>
            <input type="number" name="numDerogatoryRec" min="0" step="1" onChange={handleChange} required/>
          </div>

          <div className="field">
            <label>Delinquencies (2yr)</label>
            <input type="number" name="numDelinquency2Years" min="0" step="1" onChange={handleChange} required/>
          </div>

          <div className="field">
            <label>Chargeoffs (1yr)</label>
            <input type="number" name="numChargeoff1year" min="0" step="1" onChange={handleChange} required/>
          </div>

          <div className="field">
            <label>Inquiries (6 months)</label>
            <input type="number" name="numInquiries6Mon" min="0" step="1" onChange={handleChange} required/>
          </div>

        </div>
      </div>

      {error && <p role="alert" className="error">{error}</p>}

      <button type="submit" disabled={loading}>
        {loading ? "Calculating..." : "Calculate Risk"}
      </button>

    </form>
  );
}

export default BorrowerForm;