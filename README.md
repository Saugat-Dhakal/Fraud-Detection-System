# 💳 Credit Card Fraud Detection System

An end-to-end Machine Learning project that detects potentially fraudulent credit card transactions using Python, Logistic Regression, and Random Forest.

## 🚀 Features
- Credit card fraud prediction
- Fraud probability estimation
- Data preprocessing and exploratory data analysis
- Handling imbalanced data using SMOTE
- Logistic Regression and Random Forest models
- Model evaluation and threshold optimization
- FastAPI backend for predictions
- Interactive Streamlit dashboard
- Model persistence using Joblib

## 🛠️ Technologies Used
- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Imbalanced Data:** SMOTE (Imbalanced-learn)
- **Backend:** FastAPI, Uvicorn
- **Frontend:** Streamlit
- **Model Storage:** Joblib
- **Testing:** Pytest
- **Tools:** VS Code, Git, GitHub

## 🔄 Machine Learning Workflow
1. Dataset collection and understanding
2. Data preprocessing and cleaning
3. Exploratory Data Analysis (EDA)
4. Train, validation, and test splitting
5. Handling class imbalance using SMOTE
6. Model training and comparison
7. Model evaluation
8. Threshold optimization
9. Model saving
10. API and dashboard development

## 📊 Dataset
- Total records: 284,807
- Features: 30 input features
- Target variable: `Class`
- Class 0: Legitimate transactions
- Class 1: Fraudulent transactions
- Dataset: Credit Card Fraud Detection dataset

## 🤖 Machine Learning Models
- Logistic Regression
- Random Forest Classifier

## 📈 Model Performance

### Random Forest Evaluation

| Metric | Without Class Weight | With Class Weight |
|---|---:|---:|
| Precision | 0.9545 | 0.9014 |
| Recall | 0.8289 | 0.8421 |
| F1-Score | 0.8873 | 0.8707 |
| ROC-AUC | 0.9591 | 0.9622 |
| PR-AUC | 0.8707 | 0.8742 |

### Threshold Optimization

| Threshold | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| 0.1 | 0.7952 | 0.8684 | 0.8302 |
| 0.2 | 0.8919 | 0.8684 | 0.8800 |
| 0.4 | 0.9420 | 0.8553 | **0.8966** |

**Selected Threshold: 0.4**

The threshold was selected based on the highest F1-score among the tested values.

*Note: Performance values are from validation experiments, not the final test set.*

## 📁 Project Structure

```text
Fraud-Detection-System/
│
├── data/
│   └── raw/
├── notebooks/
├── src/
│   ├── api/
│   ├── dashboard/
│   ├── models/
│   └── preprocessing/
├── tests/
├── artifacts/
├── requirements.txt
├── pyproject.toml
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/Saugat-Dhakal/Fraud-Detection-System.git
```

**2. Navigate to the project**

```bash
cd Fraud-Detection-System
```

**3. Create a virtual environment**

```bash
python3 -m venv venv
```

**4. Activate the environment**

```bash
source venv/bin/activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Prepare the dataset**

Place `creditcard.csv` inside `data/raw/`.

## ▶️ Run the Application

**Start FastAPI Backend**

```bash
uvicorn src.api.main:app --reload --port 8000
```

API documentation:

http://127.0.0.1:8000/docs

**Start Streamlit Dashboard**

```bash
streamlit run src/dashboard/app.py
```

**Run Tests**

```bash
python -m pytest -v
```

## 🔮 Future Improvements
- Real-time fraud detection
- Integration of advanced ML algorithms
- Explainable AI using SHAP
- Improved dashboard analytics
- Model monitoring and drift detection
- Cloud deployment and scalability

## 👨‍💻 Author

**Saugat Dhakal**

Computer Engineering Student | AI/ML Enthusiast

- **GitHub:** [Saugat-Dhakal](https://github.com/Saugat-Dhakal)
- **LinkedIn:** [Saugat Dhakal](https://www.linkedin.com/in/saugat-dhakal/)
