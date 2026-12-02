# Customer Churn Prediction using an Artificial Neural Network

Predicts whether a bank customer is likely to leave (churn). The model is a neural network built with TensorFlow/Keras, and a Streamlit app lets you enter a customer profile and get a churn probability.

## Dataset
`Churn_Modelling.csv` (included in this repo): 10,000 bank customers with attributes such as credit score, geography, gender, age, tenure, balance, number of products, credit-card and active-member flags, and estimated salary. The target is `Exited` (1 = churned). About 20% of customers churned.

## Approach
1. Dropped identifier columns (`RowNumber`, `CustomerId`, `Surname`).
2. Encoded `Gender` with a label encoder and `Geography` with one-hot encoding.
3. Split the data 80/20 (`random_state=42`) and standardised the features.
4. Built an ANN: `Dense(64, ReLU)` → `Dense(32, ReLU)` → `Dense(1, sigmoid)`, trained with Adam (learning rate 0.01) and binary cross-entropy.
5. Used early stopping (patience 10, best weights restored) and TensorBoard logging to control overfitting and track training.
6. Saved the model, encoders and scaler so the app can reuse them.

## Results
About **86% accuracy** on the 20% held-out set.

## Run locally
Requires Python 3.9–3.11 (TensorFlow 2.15).

```bash
git clone https://github.com/karthikcompute/ANN-Classification-Churn.git
cd ANN-Classification-Churn
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Repository structure
| File | Purpose |
|---|---|
| `experiments.ipynb` | Data preprocessing, model training and evaluation |
| `prediction.ipynb` | Predicting churn for a single customer |
| `app.py` | Streamlit web app |
| `model.h5` | Trained neural network |
| `label_encoder_gender.pkl`, `onehot_encoder_geo.pkl`, `scaler.pkl` | Saved preprocessing objects |
| `Churn_Modelling.csv` | Dataset |

## Tech stack
Python, TensorFlow, Keras, Scikit-learn, Pandas, NumPy, Streamlit, TensorBoard

## Limitations and next steps
- Only accuracy is reported. About 80% of customers do not churn, so accuracy alone looks better than it is; add a confusion matrix, precision, recall, F1 and ROC-AUC.
- The test set is also used as the validation set for early stopping; a separate validation split would give a cleaner estimate.
- Host the app (for example on Streamlit Community Cloud) so it can be tried without installing anything.

---
Built by [Karthik T](https://www.linkedin.com/in/karthik-t-932564369/)
