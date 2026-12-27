# models

`model_pipeline.pkl`: joblib dump of preprocessor + LightGBM, produced by
`../notebooks/model_training.ipynb`. Tracked in git and copied into the Docker image.

- Loads with scikit-learn 1.7.1, category_encoders 2.8.1, numpy 1.x, pandas 2.x. Newer
  category_encoders (2.13.0) loads it but fails at predict time.
- Unpickling runs code: only load files built from this repo.
- Unknown `grade`, `purpose`, `term`, `homeOwnership` or `yearsEmployment` values can raise;
  unknown `residentialState` falls back to the target encoder's default.
