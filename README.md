# Loan Approval Prediction — Educational ML Demo

**Live demo:** [Open the Streamlit application](https://loan-approval-app-fws646gfm834mwopk4uzxe.streamlit.app/)

A Streamlit interface that demonstrates how a pre-trained classification model can turn applicant inputs into a binary loan-approval prediction.

## What the application demonstrates

- Collecting numerical and categorical features from a form.
- Applying log and square-root transformations, ordinal encodings and one-hot features.
- Aligning inference inputs with the model's saved feature-column order.
- Displaying predicted class and model probability.

## Run locally

```bash
python -m venv .venv
# Activate the environment for your operating system.
pip install -r requirements.txt
streamlit run app.py
```

The app loads the included `model.pkl` and `columns.pkl`. Pickle artifacts must only be loaded from trusted sources. Use the original training environment if scikit-learn serialization compatibility issues arise.

## Repository structure

| File | Purpose |
| --- | --- |
| `app.py` | User interface, feature transformation and inference |
| `model.pkl` | Saved classifier |
| `columns.pkl` | Training-column order used during inference |
| `requirements.txt` | Python runtime dependencies |

## Evaluation and limitations

The original training dataset, preprocessing notebook and model evaluation are not present in this repository. Therefore, no validation accuracy, fairness, calibration or generalization claims are made here. A predicted probability is **not** a guarantee of approval.

This application is for educational demonstration only, not a real lending or eligibility decision system. Some inputs, including gender, may introduce unfairness. An expanded version should document the training dataset and its permitted use, evaluate performance and calibration, assess group-level bias, and use a reproducible preprocessing pipeline. Currency labels should also be verified against the original training data's units.

## Future work

- Restore the original training notebook and dataset provenance.
- Add a held-out evaluation report, confusion matrix and threshold analysis.
- Validate preprocessing and input constraints.
- Package preprocessing and classifier in one reproducible pipeline.
