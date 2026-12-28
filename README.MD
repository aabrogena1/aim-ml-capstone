# Customer Churn Prediction

Our company is helping business acquire and keep more customers via various applications such as CRM, ERP extensions and Workflow systems.

My capstone project for the AIM Machine Learning course: predicting which online-store customers are likely to leave, and which of them are worth trying to keep. This will aid in our business to help score the customers if its worth pursuing or not.

Alvin Aldrich C. Abrogena

## What I did

I used the [E-Commerce Behavior dataset](https://www.kaggle.com/datasets/lorenzoscaturchio/ecommerce-behavior) from Kaggle (synthetic data, 10,000 customers across 5 tables). I cleaned the data, built 33 features for each customer, and compared 8 machine learning models.

The best one was a tuned logistic regression. On customers it had never seen, it got a ROC-AUC of 0.684 and caught 226 of the 339 customers who left. The biggest factor by far was the customer's segment (VIP, Regular, Budget Shopper and so on).

I also checked the model for bias. Removing gender, age and country made it fairer without making it less accurate. Finally, I simulated a $50 retention offer: sending it to everyone loses money, but sending it only to customers worth saving earned about $6,000 on the test set.

One limitation: the data is synthetic, and churn in it depends almost only on segment, so the results show the method rather than real customer behaviour.

## Folders

- `data/raw/` – the original CSV files from Kaggle
- `data/cleaned/` – the cleaned tables, cleaning log and data dictionary
- `notebooks/` – the main notebook with all the steps and outputs
- `src/` – the same code as a Python script
- `models/` – the trained models and result tables
- `reports/` – charts, slide decks, the final report and a short demo video

## How to run it

```bash
git clone https://github.com/aabrogena1/aim-ml-capstone.git
cd aim-ml-capstone
pip install -r requirements.txt
```

Then either open `notebooks/capstone_churn.ipynb` in Jupyter and click Run All, or run:

```bash
python src/churn_pipeline.py
```

It takes about a minute and a half. I used `random_state = 42` everywhere, so you should get the same numbers.

To use the saved model without retraining:

```python
import pickle
with open("models/final_churn_model.pkl", "rb") as f:
    model = pickle.load(f)
```

## Data license

The dataset was made by Lorenzo Scaturchio and is shared under GPL-3.0 (see `data/raw/DATASET_README.md`).
