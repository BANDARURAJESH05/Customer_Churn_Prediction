# Customer Churn Prediction

A machine learning web application that predicts whether a telecom customer is likely to **leave (churn)** or **stay**, and shows the churn probability.

| | |
|---|---|
| **Live demo** | [Open the app](https://customer-churn-prediction-2d2f.onrender.com) |
| **LinkedIn** | [Connect with me](https://www.linkedin.com/in/bandarurajesh-) |
| **Dataset** | Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`) |
| **Final model** | AdaBoost with Decision Tree (depth 4) base estimators |
| **Tech stack** | Python, pandas, scikit-learn, imbalanced-learn, Flask, Gunicorn, HTML/CSS |

> Replace `YOUR_RENDER_LINK_HERE` and `YOUR_LINKEDIN_LINK_HERE` with your real links.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Project Structure](#2-project-structure)
3. [Installation](#3-installation)
4. [Step-by-Step: How the Project Works](#4-step-by-step-how-the-project-works)
5. [Training the Model](#5-training-the-model)
6. [Running the Web App Locally](#6-running-the-web-app-locally)
7. [Using the Web App](#7-using-the-web-app)
8. [Deploying to Render (Step by Step)](#8-deploying-to-render-step-by-step)
9. [Troubleshooting](#9-troubleshooting)
10. [Author](#10-author)

---

## 1. Problem Statement

Winning a new customer costs far more than keeping an existing one. Telecom companies therefore want to know **which customers are about to cancel**, so they can offer a discount or a better plan before it happens.

This project takes a customer's details (account, services, contract and billing) and predicts:

- **Likely to leave** or **Likely to stay**
- The **churn probability** as a percentage

---

## 2. Project Structure

```
customer-churn/
├── WA_Fn-UseC_-Telco-Customer-Churn.csv   # dataset
│
├── main.py                       # runs the full training pipeline
├── log_code.py                   # logging setup used by every module
├── handling_missing_values.py    # missing value handling
├── vt_outliers_checking.py       # variable transformation / outlier check
├── fs.py                         # feature selection
├── cat_to_num.py                 # categorical to numerical encoding
├── data_balancing.py             # SMOTE balancing
├── all_models.py                 # trains and compares 8 algorithms
│
├── model.pkl                     # trained model (created by main.py)
├── scaler.pkl                    # fitted StandardScaler (created by main.py)
│
├── app.py                        # Flask application
├── templates/
│   └── index.html                # web page (must be inside "templates")
├── Procfile                      # start command for deployment
├── requirements.txt              # Python dependencies
└── README.md
```

> If your training script has a different name than `main.py`, use that name wherever this README says `main.py`.

---

## 3. Installation

**Requirements:** Python 3.9 or newer and Git.

**Step 1: Get the code**

```bash
git clone YOUR_GITHUB_REPO_LINK_HERE
cd YOUR_REPOSITORY_FOLDER_NAME
```

**Step 2: Create and activate a virtual environment**

```bash
python -m venv venv

venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux
```

**Step 3: Install the dependencies**

```bash
pip install -r requirements.txt
```

**`requirements.txt`**

```
flask
gunicorn
numpy
pandas
scipy
scikit-learn
imbalanced-learn
xgboost
matplotlib
seaborn
```

> **Important:** `model.pkl` and `scaler.pkl` are pickle files. Install the **same scikit-learn version** you used for training, otherwise loading them can fail. Run `pip freeze` in your training environment and pin the version, for example `scikit-learn==1.5.2`.

---

## 4. Step-by-Step: How the Project Works

The training pipeline lives in `main.py` (class `CUSTOMER_RETENTION_SYSTEM`) and runs these steps in order.

### Step 1: Load and prepare the data

- Read the CSV file.
- Drop `customerID`, because it is only an identifier.
- Convert `TotalCharges` to numbers. A few rows contain blank text, which becomes `NaN`.
- Convert the target `Churn` to numbers: **Yes = 1, No = 0**.
- Split the data into **80% training and 20% testing** (`random_state=42`).

The split happens **before** missing value handling, encoding, balancing and scaling, so the test data does not influence those training steps. This helps prevent data leakage.

### Step 2: Handle missing values (`handling_missing_values.py`)

Only `TotalCharges` has missing values. Nine techniques were compared: mean, median, mode, arbitrary value, constant, end-of-distribution, random sample, forward fill and interpolation. Each was checked against the original standard deviation, and **mode** was chosen as the best. The filled column is saved as `TotalCharges_replaced`.

### Step 3: Separate numerical and categorical columns

The data is divided into numerical columns (`SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges_replaced`) and categorical columns (everything else), because each type needs different processing.

### Step 4: Check outliers (`vt_outliers_checking.py`)

KDE plots and box plots were used to check every numerical column. The only outlier was in `SeniorCitizen`, which is a binary (0/1) column, so **no transformation was needed**.

### Step 5: Feature selection (`fs.py`)

Three checks were applied to the numerical columns:

1. **Constant features** (variance threshold 0.0)
2. **Quasi-constant features** (variance threshold 0.1)
3. **Hypothesis testing** (Pearson correlation p-values against the target)

No columns had to be removed.

### Step 6: Convert categorical columns to numbers (`cat_to_num.py`)

| Column | Encoding | Reason |
|--------|----------|--------|
| `Contract` | **Ordinal** (Month-to-month = 0, One year = 1, Two year = 2) | The categories have a natural order |
| All other categorical columns | **One-hot** with `drop='first'` | No order between categories; dropping the first category avoids redundant columns |

### Step 7: Balance the data (`data_balancing.py`)

Churned customers are the minority class. **SMOTE** creates synthetic examples of the minority class so the model does not simply favour "stay". It is applied to the **training data only**.

### Step 8: Scale the data

`StandardScaler` is fitted on the balanced training data and applied to the test data. It is saved as **`scaler.pkl`**, because the web app must scale new inputs the same way.

### Step 9: Compare models (`all_models.py`)

Eight algorithms were trained and compared: KNN, Naive Bayes, Logistic Regression, Decision Tree, Random Forest, AdaBoost, Gradient Boosting and XGBoost. **AdaBoost** was selected.

### Step 10: Tune and train the final model

`RandomizedSearchCV` (50 iterations, 5-fold cross-validation, scoring `roc_auc`) found the best settings:

```python
AdaBoostClassifier(
    n_estimators=500,
    learning_rate=0.1,
    estimator=DecisionTreeClassifier(max_depth=4, random_state=42),
)
```

The model is evaluated with a confusion matrix, accuracy score and classification report (written to the log), then saved as **`model.pkl`**.

### The model's input

The form collects **19 fields**. After encoding they become **29 model columns**, in this exact order:

1. **24 one-hot columns:** `gender_Male`, `Partner_Yes`, `Dependents_Yes`, `PhoneService_Yes`, `MultipleLines_No phone service`, `MultipleLines_Yes`, `InternetService_Fiber optic`, `InternetService_No`, then `_No internet service` and `_Yes` for each of `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV` and `StreamingMovies`, then `PaperlessBilling_Yes`, `PaymentMethod_Credit card (automatic)`, `PaymentMethod_Electronic check`, `PaymentMethod_Mailed check`
2. **1 ordinal column:** `Contract_res`
3. **4 numerical columns:** `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges_replaced`

`app.py` performs this same conversion for every prediction.

---

## 5. Training the Model

Put the CSV in the project folder and run:

```bash
python main.py
```

When it finishes, `model.pkl` and `scaler.pkl` appear in the folder. Repeat this only if you change the data or the pipeline.

---

## 6. Running the Web App Locally

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser. If the terminal shows a different address after `Running on`, use that one.

This address only works on your own computer, and only while the terminal running `python app.py` stays open. The public version is the live demo link at the top of this page.

---

## 7. Using the Web App

1. Open the **live demo** link at the top of this page (or `http://127.0.0.1:5000` if you are running it locally).
2. Fill in the **Customer Details**.
3. Fill in the **Services Information**.
4. Fill in the **Contract & Billing** section.
5. Click **Predict Customer Churn**.
6. Read the result: the churn probability, the progress bar and the verdict (**Likely to leave** or **Likely to stay**).
7. Click **Reset** to start again.

**Built-in rules**

- If *Phone Service* is **No**, *Multiple Lines* is set to "No phone service".
- If *Internet Service* is **No**, all six internet add-ons are set to "No internet service".
- If *Total Charges* is left blank, it is calculated as `tenure × monthly charges`.

### Sample customer to test with

| Field | Value |
|-------|-------|
| Gender | Female |
| Senior Citizen | No |
| Partner | No |
| Dependents | No |
| Tenure (months) | 54 |
| Phone Service | Yes |
| Multiple Lines | Yes |
| Internet Service | Fiber optic |
| Online Security | No |
| Online Backup | Yes |
| Device Protection | No |
| Tech Support | No |
| Streaming TV | Yes |
| Streaming Movies | Yes |
| Contract | Two year |
| Paperless Billing | Yes |
| Payment Method | Bank transfer (automatic) |
| Monthly Charges | 97.2 |
| Total Charges | 5129.45 |

This is the same customer used for the sample test inside `model_training` in `main.py`.

> The model is trained on SMOTE-balanced data, so the percentage is best read as a relative risk score rather than an exact real-world churn rate.

---

## 8. Deploying to Render (Step by Step)

### Part A: Prepare the project

1. Make sure the folder contains: `app.py`, `templates/index.html`, `model.pkl`, `scaler.pkl`, `Procfile` and `requirements.txt`.
2. Check that `requirements.txt` includes `gunicorn` and that the scikit-learn version matches the one used for training.
3. The `Procfile` must contain exactly this one line, with **no spaces around the colons**:

   ```
   web: gunicorn app:app
   ```

   (`app:app` means "the `app` object inside `app.py`".)

### Part B: Upload the project to GitHub

```bash
git init
git add .
git commit -m "Customer churn prediction app"
git branch -M main
git remote add origin YOUR_GITHUB_REPO_LINK_HERE
git push -u origin main
```

Make sure `model.pkl` and `scaler.pkl` are included in the push. If you add a `.gitignore`, do not ignore `*.pkl`.

### Part C: Create the service on Render

1. Sign in at [render.com](https://render.com) with your GitHub account.
2. Click **New +** and choose **Web Service**.
3. Select your churn repository.
4. Fill in the settings:

   | Setting | Value |
   |---------|-------|
   | Language / Runtime | Python 3 |
   | Branch | `main` |
   | Build Command | `pip install -r requirements.txt` |
   | Start Command | `gunicorn app:app` |
   | Instance Type | Free |

5. Click **Create Web Service** and wait for the build to finish.
6. When the log shows the service is live, copy the URL at the top of the page. It looks like `https://your-app-name.onrender.com`.

### Part D: Add your links to this README

1. Paste the Render URL in place of `YOUR_RENDER_LINK_HERE` at the top of this file.
2. Paste your LinkedIn profile URL in place of `YOUR_LINKEDIN_LINK_HERE`.
3. Commit and push again:

   ```bash
   git add README.md
   git commit -m "Add live demo and LinkedIn links"
   git push
   ```

> Free Render services can go to sleep after a period of no traffic, so the first visit may take a short while to load.

---

## 9. Troubleshooting

| Problem | Fix |
|---------|-----|
| `TemplateNotFound: index.html` | Put `index.html` inside a folder named `templates` next to `app.py` |
| `FileNotFoundError: model.pkl` | Run `python main.py` first, or make sure both `.pkl` files are in the same folder as `app.py` and pushed to GitHub |
| `KeyError` mentioning a column name | The columns built in `app.py` do not match the training columns. Print `scaler.feature_names_in_` and compare |
| Warnings or errors when loading the pickles | The scikit-learn version differs from training. Install the matching version |
| Render build fails | Check the build log. Most often a package is missing from `requirements.txt` |
| Render shows "Application failed to respond" | Check the start command is `gunicorn app:app` and that the `Procfile` has no extra spaces |
| `gunicorn` does not run on Windows | Use `python app.py` locally; Gunicorn works on Render's Linux servers |

---

## 10. Author

**Rajesh**

- LinkedIn: [YOUR_LINKEDIN_LINK_HERE](https://www.linkedin.com/in/bandarurajesh-)
- Live demo: [YOUR_RENDER_LINK_HERE](https://customer-churn-prediction-2d2f.onrender.com)
