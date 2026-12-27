import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent

loan_df = pd.read_csv(ROOT / "data" / "Loan.txt", sep = '\t')
borrower_df = pd.read_csv(ROOT / "data" / "Borrower.txt", sep='\t')

conn = sqlite3.connect(ROOT / "database" / "creditpathai.db")

loan_df.to_sql("loans", conn, if_exists="replace", index=False)
borrower_df.to_sql("borrowers", conn, if_exists="replace", index=False)

conn.close()

print("CSV Successfully converted to SQLite")