# SMS Spam Detection (UCI)

A lean, reproducible pipeline for classifying SMS messages as **spam** or **ham** using TF-IDF features and three classic models (LR, Linear SVM, Multinomial NB). Evaluated with **PR-AUC** and **F1**.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt


python run.py train --data data/SMSSpamCollection --out models/best_pipeline.joblib

python run.py predict "Congratulations! You won a free ticket" "Hey, are we still on for 6?"
