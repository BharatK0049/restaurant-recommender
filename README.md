# Restaurant Recommendation Engine
Problem Statement
Predict which vendor a customer will order from, given their location and order history. Binary classification per (Customer, Location, Vendor) triplet.

## Evaluation Metric
AUC-ROC (Area Under the Receiver Operating Characteristic Curve) — measures the model's ability to rank positive pairs (customer will order) above negative pairs (customer won't order).

## Dataset Overview
| File | Description |
| --- | --- |
| train_customers.csv | Customer demographics (gender, etc.) |
| train_vendors.csv | Vendor details — ratings, delivery charge, preparation time, tags |
| train_orders.csv | Historical order transactions linking customers to vendors |
| train_locations.csv | Customer delivery location data with location_number |
| test_customers.csv | Customers to predict for (no order history available) |
| test_locations.csv | Delivery locations for test customers |
| SampleSubmission.csv | Required format: CID X LOC_NUM X VENDOR, target |

## Exploratory Data Analysis

### Class Imbalance
The dataset is severely imbalanced — only ~2.3% of all possible customer-vendor pairs are positive (has_ordered = 1), with ~97.7% being negative. This required using scale_pos_weight in LightGBM and class_weight='balanced' in Logistic Regression to prevent the model from predicting all zeros.

### Customer Behaviour

- Customers vary widely in order frequency, average spend, and vendor diversity
- A subset of customers show strong vendor loyalty (high favourite_rate)
- Order patterns show variation by hour of day and weekday vs. weekend
- Promo usage is a notable behavioural signal

### Vendor Characteristics
- Vendors differ significantly in ratings, delivery charges, preparation times, and discount offerings
- vendor_tag_name encodes food category combinations (e.g. "Burgers,Fries,Desserts") — highly granular with 80+ unique combinations

- Vendor popularity (total orders, unique customers served) varies considerably

### Leakage Detection
Initial feature engineering included cv_order_count, cv_avg_spend, and cv_last_order (customer-vendor interaction features derived directly from the training orders). These caused data leakage — positive pairs always had non-zero values while negatives had exactly 0, giving the model a perfect AUC artificially. These features were dropped from the final model.

## Feature Engineering

### Customer-Level Features (aggregated from train orders)

| Feature | Description |
| --- | --- |
| total_orders | Total number of orders placed |
| unique_vendors | Number of distinct vendors ordered from |
| avg_spend | Mean grand total per order |
| avg_items | Mean item count per order |
| promo_usage_rate | Fraction of orders with a promo applied |
| favourite_rate | Fraction of orders marked as favourite |
| preferred_hour | Modal hour of ordering |
| weekend_order_rate | Fraction of orders on weekends |
| gender | Encoded: male=0, female=1, unknown=-1 |
| tag_* (~30 cols) | Per-category order count (exploded from vendor_tag_name) |

### Vendor-Level Features (aggregated from train orders + vendor table)

| Feature | Description |
| --- | --- |
| vendor_total_orders | Total orders received |
| vendor_unique_custs | Unique customers served |
| vendor_avg_spend | Mean spend per order |
| vendor_median_rating | Median customer rating |
| vendor_rating_count | Number of ratings |
| delivery_charge | Static delivery fee |
| serving_distance | Coverage radius |
| prepration_time | Preparation time in minutes |
| discount_percentage | Discount offered |
| vendor_rating | Overall vendor rating |
| vendor_tag_encoded | LabelEncoded food category string |

## Training Table Construction
All unique (customer_id, vendor_id) pairs were cross-joined to form the full training table. Positive labels (has_ordered=1) were merged in from actual order history; unmatched pairs were assigned has_ordered=0. This resulted in ~2.74 million rows.

## Model Selection
### Baseline — Logistic Regression
- Used StandardScaler for feature normalisation

- class_weight='balanced' to handle imbalance

- Validation AUC: 0.7776

- Useful as a linear baseline; interpretable but limited on non-linear interactions

### Final Model — LightGBM
- Gradient boosted decision trees; handles non-linearity, missing values, and imbalance natively

- scale_pos_weight = neg/pos (~43×) to upweight positive examples

- early_stopping(50) on validation AUC to prevent overfitting

- Key hyperparameters: n_estimators=1000, learning_rate=0.02, num_leaves=127, min_child_samples=50, subsample=0.8, colsample_bytree=0.8

- Validation AUC: 0.8997

#### Why LightGBM over XGBoost/others
- LightGBM's leaf-wise tree growth is well-suited to large, sparse datasets like this cross-joined customer-vendor table. It also natively handles the mix of continuous and low-cardinality encoded features without requiring extensive preprocessing.

### Quickstart

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/Restaurant-Recommendation-Engine.git
cd Restaurant-Recommendation-Engine

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place raw data CSVs in data/raw/

# 4. Run the pipeline
python main.py
```

### Requirements

```
pandas
numpy
scikit-learn
lightgbm
bertopic
sentence-transformers
gensim
matplotlib
```