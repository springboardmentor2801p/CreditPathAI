# notebooks

Run order: `../setupdb.py` → `data_preprocessing-1.ipynb` → `eda.ipynb` (exploration only) →
`model_training.ipynb`.

- Preprocessing merges `loans` and `borrowers` on `memberId` into table `preprocessed_data`.
  Training reads that table. `eda.ipynb` writes `preprocessed_loan`, which training does not use.
- Target `loanStatus`: Default = 0, Current = 1 (about 10% defaults), balanced with SMOTE.
- The saved model is one sklearn `Pipeline` (preprocessor + tuned LightGBM) written to
  `../models/model_pipeline.pkl`. It must take raw string categories, as the API sends them.
- Database and model paths are hardcoded to `D:\jai\...`; change them before running elsewhere.
- Extra libraries: `category_encoders`, `imbalanced-learn`, `xgboost`, `matplotlib`, `seaborn`.
- After retraining: update the pins in `../requirements-api.txt` to the versions used, check the
  category lists in `../app.py`, and run `pytest`.
