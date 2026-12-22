# 🎬 Netflix Viewers Churn Analysis & Prediction Dashboard

![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-green)
![Power BI](https://img.shields.io/badge/Power%20BI-Dashboard-yellow?logo=powerbi&logoColor=black)

An end-to-end customer churn analytics and machine learning project analyzing **50,000 Netflix viewers**. The pipeline cleans and engineers behavioral features in **Python**, trains an **XGBoost Classifier** with **SHAP (SHapley Additive exPlanations)** for model interpretability, and visualizes KPIs, behavioral diagnostics, and high-risk watchlists in a 3-page interactive **Power BI Dashboard**.

---

## 📌 Project Overview

* **Dataset:** `netflix_user_behavior_churn_50000.csv` (50,000 customer records, 20 raw features including demographics, subscription details, device usage, engagement metrics, and churn status).
* **Goal:** Identify key behavioral drivers of customer churn, accurately predict active users at risk of churning, and translate predictions into actionable retention strategies.
* **Tech Stack:** Python (`Pandas`, `NumPy`, `Scikit-Learn`, `XGBoost`, `SHAP`, `Matplotlib`, `Seaborn`), Power BI (DAX, Data Visualization).

---

## ⚙️ Data Preprocessing & Feature Engineering (Python)

Before loading the cleaned dataset (`clean_transformed.csv`) into Power BI and training the ML models, the following transformations were performed:

1. **ID Removal:** Dropped `user_id` prior to model training to prevent data leakage.
2. **Engineered Features:**
    - `engagement_rate`: Composite metric calculated as:
  `(watch_sessions_per_week + completion_rate + recommendation_click_rate) / 3`
    - `inactivity_status`: Categorized `days_since_last_login` into `active` (< 7 days), `less active` (7–30 days), `inactive` (30–60 days), and `churn prone` (> 60   days).
    - `age`: Binned numeric age (19–79) into demographic cohorts (`Teen`, `20s`, `30s`, `40s`, `50s`, `60s`, `70s`).
    - `watch_segment`: Segmented `watch_sessions_per_week` into `low` (< 4), `medium` (4–12), and `high` (≥ 12).
    - `account_age`: Grouped `account_age_months` (1–135) into `new` (< 15), `developing` (15–50), `loyal` (50–90), and `veteran` (≥ 90).
3. **Categorical Encoding:** Mapped all categorical columns (`gender`, `region`, `subscription_type`, `payment_method`, `primary_device`, `favorite_genre`, `time_of_day`, `recommendation_source`, and engineered buckets) into numerical values for tree-based modeling.
4. **Data Quality:** Verified zero missing values across all 23 features.

---

## 🤖 Machine Learning Modeling: XGBoost Classifier

The dataset was split into **80% training (40,000 rows)** and **20% testing (10,000 rows)** (`random_state=42`). Two ensemble models were evaluated:

| Model | Accuracy | Precision (Class 1) | Recall (Class 1) | F1-Score (Class 1) |
| :--- | :---: | :---: | :---: | :---: |
| Random Forest (Unscaled) | 87.12% | 0.77 | 0.56 | 0.65 |
| Random Forest (Scaled) | 87.07% | 0.76 | 0.56 | 0.65 |
| **XGBoost Classifier** | **87.91%** | **0.77** | **0.61** | **0.68** |

### Selected Model: XGBoost Configuration
```python
model_xgb = XGBClassifier(
    n_estimator=200,
    max_depth=7,
    learning_rate=0.05,
    subsample=0.7,
    eval_metric='logloss'
)
```

### Classification Report (XGBoost on Test Set)
```text
              precision    recall  f1-score   support

           0       0.90      0.95      0.93      7889
           1       0.77      0.61      0.68      2111

    accuracy                           0.88     10000
   macro avg       0.84      0.78      0.80     10000
weighted avg       0.87      0.88      0.87     10000
```

* **Why XGBoost?** Outperformed Random Forest across accuracy (**87.91%** vs. 87.12%), recall on churners (**0.61** vs. 0.56), and F1-score (**0.68** vs. 0.65).
* **Model Explainability (SHAP):** Used `shap.TreeExplainer(model_xgb)` to compute global and individual feature contributions, visualizing top drivers via SHAP Beeswarm and Bar summary plots.

---

## 📊 Power BI Dashboard Overview

The 3-page interactive Power BI dashboard brings together descriptive, diagnostic, and predictive analytics:

### Page 1: Churn Analysis
* **Headline KPIs:**
  * **Total Customers:** 50K
  * **Churn Rate:** 21.0% | **Retention Rate:** 79.0%
  * **Average Weekly Watch Time:** 277.95 minutes
* **Key Findings:**
  * **Region:** Oceania has the highest churn rate (**22.4%**), despite a smaller customer base (2.0K). Asia has the largest base (16.0K) with a **21.3%** churn rate.
  * **Age Group:** Viewers in their **30s** represent the largest churned segment (**4.0K**), followed by 40s (2.4K) and 20s (2.4K).
  * **Subscription:** **Basic** plan users account for **62.2%** of all churns, compared to Standard (29.5%) and Premium (8.3%).
  * **Device & Genre:** **Mobile** viewers churn the most (4.5K) vs. Tablet (1.1K). **Drama** recorded the highest churn volume (2.0K), while **Horror** had the lowest (0.9K).

### Page 2: Customer Behavior Analysis
* **Last Login Impact:** Peak churn volume occurs in **Days 1–5 (400+)** with a secondary wave between **Days 25–40**.
* **Watch Sessions / Week:** Strong inverse relationship between weekly sessions and churn rate:
  * **1 Session/week:** **27.4%** churn (31.6K users)
  * **5 Sessions/week:** **3.3%** churn (1.2K users)
* **Session Tier Risk:** **Low Tier** users show a **36.3%** churn rate vs. **3.2%** for **High Tier** users.

### Page 3: Churn Predictions (XGBoost + SHAP Integration)
* **Churn Risk Zones:**
  * **Low Risk ($<30\%$):** 38K users
  * **Medium Risk ($30\text{--}70\%$):** 7K users
  * **High Risk ($>70\%$):** **6K users (CRITICAL)**
* **Top 5 Churn Drivers (by Impact Volume):**
  1. `days_since_last_login` (**6.7K**)
  2. `engagement_rate` (**0.8K**)
  3. `subscription_type` (**0.7K**)
  4. `avg_watch_time_minutes_per_week` (**0.7K**)
  5. `payment_method` (**0.7K**)
* **High-Risk Watchlist:** Actionable table listing active users (`Churned = 0`) ranked by `Churn-Probability` (e.g., `N00524` at **0.97**, `N02947` at **0.97**, `N10658` at **0.95**) alongside their primary churn driver.

---

## 💡 Actionable Business Recommendations

1. **Target the 6K High-Risk Active Users:** Trigger automated win-back campaigns, personalized content recommendations, and limited-time retention offers for active users with churn probability > 70%.
2. **Intervene on Inactivity Early:** Since `days_since_last_login` is the #1 churn driver (6.7K impact), launch push notification / email re-engagement nudges after 7–14 days of inactivity before users hit the critical > 30-day window.
3. **Convert Low-Session & Basic Plan Viewers:** Encourage users with 1–2 sessions/week to build viewing habits via curated "binge-worthy" lists and offer flexible upgrade incentives from Basic (62.2% of churn) to Standard/Premium tiers.
4. **Optimize Mobile Experience:** Prioritize UI/UX improvements, offline download reminders, and shorter episodic content discovery for Mobile viewers (4.5K churns).

---

## 🚀 How to Run

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/akashyadav192000-sudo/your-repo-name.git
   cd your-repo-name
   ```
2. **Install Dependencies:**
   ```bash
   pip install pandas numpy seaborn matplotlib scikit-learn xgboost shap
   ```
3. **Run the Notebook:**
   Execute the Jupyter notebook to preprocess `netflix_user_behavior_churn_50000.csv`, train the `XGBClassifier`, and generate SHAP plots.
4. **Open Power BI Dashboard:**
   Load the data by running **churn_predict.py** script directly into powerBIs get_data python script. Use **output_df** for the further analysis.
