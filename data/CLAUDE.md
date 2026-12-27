# data (and ../database)

- `Loan.txt`, `Borrower.txt`: tab-separated source files, 100,000 rows each, joined on `memberId`.
  `setupdb.py` loads these.
- `Microsoft_Loan.csv`, `Microsoft_Borrower.csv`, `processed_raw.csv`: other copies/exports;
  no script in the repo reads them.
- `../database/creditpathai.db`: SQLite with `loans`, `borrowers`, `preprocessed_data`.
  Used by notebooks only; the API never touches it.
- These are large tracked files. Don't print them whole, and keep them out of the Docker image
  (`.dockerignore` is an allow-list).
