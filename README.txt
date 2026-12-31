EXPLAINABLE FRAUD DETECTION FOR DIGITAL PAYMENTS
Banking / FinTech project combining Machine Learning, Deep Learning and GenAI

Student: Nikhil Das
Guide: Anju Ma'am
Institute: Techmindz


1. WHAT THIS PROJECT DOES
-------------------------
It finds suspicious card payments, explains each one in plain English, and
checks that the written explanation matches the evidence.
- Detection: LightGBM model (final model), scored on the last 20% of the data by time.
- Explanation: SHAP shows which features pushed a score up or down.
- Report: code writes the facts; a small local language model (Llama 3.2, 3B,
  via Ollama) writes one short note; a grounding check hides any report that
  does not match the evidence.
- Delivered through a FastAPI service and a Streamlit analyst interface, both in Docker.


2. DATASET
----------
IEEE-CIS Fraud Detection (Kaggle):
https://www.kaggle.com/c/ieee-fraud-detection
The original Kaggle files (data/raw) are not included, to keep the upload small.
Download them from the link above if you want to rerun notebook 01. The processed
feature file used by the API is in the data folder.


3. FOLDER CONTENTS
------------------
- Notebooks 01 to 08: loading and cleaning, EDA, features and split, models,
  autoencoder, SHAP, case report, grounding check
- API code (FastAPI) and interface code (Streamlit app.py)
- Dockerfile.api, Dockerfile.ui, docker-compose.yml, requirements files
- test_system.py: 16 functional, API and error-handling tests
- data/: processed data used by the API
- models/: trained model files
- figures/: charts and images from the analysis and results
- mock/: example outputs (report_examples, results_all_models, shap_examples)
- documents/: synopsis, project report and presentation


4. HOW TO RUN
-------------
Needs: Docker Desktop and Ollama installed.

1. Start Docker Desktop and wait until it is running.
2. Start Ollama and download the model once:  ollama pull llama3.2
3. Open Command Prompt in this project folder and run:  docker compose up
4. Wait 1 to 3 minutes. The API is ready when the log shows
   "Application startup complete".
5. Open the interface:  http://localhost:8501
6. Open the API documentation:  http://localhost:8000/docs
7. To stop:  press Ctrl+C, then run  docker compose down

Example transactions to try:
- 3572125 (flagged, high risk)
- 3540441 (flagged, high risk)
- 3518831 (not flagged, low risk)


5. API ENDPOINTS
----------------
GET  /health    service check
POST /predict   fraud score, flagged, risk level
POST /explain   readable facts and SHAP reasons
POST /report    case report with grounding check
GET  /alerts    flagged transactions, highest score first
GET  /metrics   model results
Every POST body is: {"transaction_id": 3572125}


6. MAIN RESULTS (TEST SET, LAST 20% BY TIME)
--------------------------------------------
LightGBM: PR-AUC 0.544 (baseline logistic regression 0.311), ROC-AUC 0.905
Threshold 0.1684: precision 0.611, recall 0.465
Report grounding check: 93% passed on 30 reports
System tests: 16 of 16 passed
