Student Grade Prediction
========================

Files:
- dataset.csv : sample dataset
- train_model.py : trains models and saves student_model.pkl and label_encoder.pkl
- app.py : Streamlit app that loads the saved model and makes predictions
- requirements.txt : python dependencies

Quick start:
1. Create and activate a virtualenv
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
2. Install:
   pip install -r requirements.txt
3. Train model:
   python train_model.py
4. Run Streamlit app:
   streamlit run app.py
