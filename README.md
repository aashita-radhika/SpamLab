# SpamLab

SpamLab is a machine-learning project that classifies email text as **spam** or **ham** (legitimate email). It includes notebooks for preparing data and training four classifiers, plus a small web app where you can paste an email and compare the models' predictions.

<img src="spam-lab-app.png" alt="SpamLab web app showing an email verdict, four model results, and the evaluation scorecard" width="100%">

## What the web app shows

- An overall verdict based on a majority vote from Random Forest, Naive Bayes, Logistic Regression, and Linear SVM, with a separate high-risk warning for unsolicited reward offers requesting financial details.
- The individual prediction from each model.
- Spam probabilities for Random Forest, Naive Bayes, and Logistic Regression. Linear SVM reports a decision margin, not a probability.
- Word hints showing how each model's score changes when a word is removed. These are directional clues about model behavior, not proof of why an email was written or a guarantee that a word caused the result.
- When the high-risk warning is active, the app explains that separately and still displays the models' original vote. This rule is a heuristic and can make mistakes.
- A comparison table with the saved test-set Accuracy, Precision, Recall, F1 Score, and ROC-AUC results.

## Project layout

```text
SpamLab/
|-- backend/
|   |-- main.py                 # FastAPI app and API routes
|   |-- predict.py              # Loads models, predicts, and calculates word hints
|   |-- requirements.txt        # Python dependencies
|   `-- static/                 # Web page, styles, and browser-side behavior
|-- dataset/
|   |-- emails.csv
|   `-- emails_cleaned.csv
|-- evaluation_results/         # Per-model test metrics in CSV files
|-- models/                     # Saved models, vectorizer, and train/test matrices
`-- notebooks/                  # Data exploration, preprocessing, training, evaluation
```

## Requirements

- Python installed on your computer.
- The packages listed in `backend/requirements.txt`.
- The saved files in `models/` and evaluation CSV files in `evaluation_results/` to use the app.

## Set up and run the web app

Run these commands from the project root (the folder containing this README). In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
python -m uvicorn backend.main:app --reload
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser. The interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

If PowerShell prevents environment activation, you can call the environment's Python directly after creating it:

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

The API provides:

- `GET /api/health` to check whether the saved model files are available.
- `GET /api/metrics` to load the evaluation CSV results.
- `POST /api/predict` to classify email text. The request body is JSON, for example: `{"email":"Your email text here"}`.

## Rebuild models and evaluation results

Run the notebooks in order from the project root or from the `notebooks/` directory:

1. `01_eda.ipynb` explores the dataset.
2. `02_preprocessing.ipynb` cleans email text, splits training and test data, creates TF-IDF features, and saves the shared preprocessing files in `models/`.
3. Run `03_random_forest.ipynb`, `04_naive_bayes.ipynb`, `05_logistic_regression.ipynb`, and `06_linear_svm.ipynb` to train and save each classifier and its metrics.
4. `07_model_evaluation.ipynb` compares the model results.

The web app needs these files in `models/`: `tfidf_vectorizer.pkl`, `random_forest_model.pkl`, `naive_bayes_model.pkl`, `logistic_regression_model.pkl`, and `linear_svm_model.pkl`. The scorecard reads the model-specific CSV files from `evaluation_results/`.

## How prediction works

The API applies the same basic text cleaning used during preprocessing, transforms the text with the saved TF-IDF vectorizer, and gives that feature representation to each saved model. Each model independently classifies the email. The displayed overall result is the majority vote; if the models split evenly, the app reports **Split decision**.

For the word hints, the API removes one known word at a time, asks the model for a new score, and compares it with the original score. The hints indicate words whose removal moved the score toward or away from spam. They should not be treated as a definitive explanation of the model or as a security guarantee.

## Data and privacy note

The app analyzes text submitted to the local backend and does not intentionally save submitted email text to a file. Avoid submitting sensitive or private messages unless you understand the environment where the app is running and have reviewed its privacy requirements. The current model is a project/demo classifier, not a substitute for an email security system.
