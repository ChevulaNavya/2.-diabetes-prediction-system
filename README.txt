# Diabetes Prediction Streamlit App (No API Keys)

## Included files
- `app.py`: Streamlit application
- `synthetic_diabetes_demo_dataset.csv`: generated demonstration dataset (1,500 rows)
- `requirements.txt`: Python dependencies

## Run locally
1. Install Python 3.10 or newer.
2. Extract this folder.
3. Open a terminal in this folder.
4. Run:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
5. Open the local URL printed by Streamlit (usually http://localhost:8501).

## Run in Google Colab
In a Colab cell, upload/extract the ZIP, then run:
```python
!pip install -r requirements.txt
!streamlit run app.py &>/content/streamlit.log &
```
For a public tunnel, use a tunnel service only if your institution permits it; this project does not require an API key.

## Outputs
The app displays:
- Diabetes type/category
- Kidney disease
- Diabetic eye disease
- Neuropathy
- Cardiovascular disease
- Hypertension risk
- Additional overall complication-risk category

## Important limitations
The included CSV is synthetically generated for software demonstration and testing only. Its labels are generated from illustrative rules, not actual clinical records. Model scores and predictions are not clinically meaningful, validated, or suitable for diagnosis, screening, or treatment decisions. Replace the demo data with appropriately consented, representative, clinically labelled data and obtain expert validation before any real-world use.
