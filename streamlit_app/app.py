import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
import io
from itertools import product
import plotly.express as px
import plotly.graph_objects as go

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Restaurant Recommendation Engine",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Load artifacts ─────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("streamlit_app/model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("streamlit_app/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("streamlit_app/label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    with open("streamlit_app/train_columns.pkl", "rb") as f:
        train_cols = pickle.load(f)
    return model, scaler, le, train_cols

@st.cache_data
def load_training_data():
    train_table = pd.read_pickle("streamlit_app/train_table.pkl")
    orders      = pd.read_csv("streamlit_app/train_orders.csv", low_memory=False)
    customers   = pd.read_csv("streamlit_app/customers.csv")
    vendors     = pd.read_csv("streamlit_app/vendors.csv")
    return train_table, orders, customers, vendors

model, scaler, le, train_cols = load_artifacts()
train_table, orders, customers, vendors = load_training_data()

# ── Helpers ────────────────────────────────────────────────────────────────
def clean_col_names(df):
    seen = {}
    new_names = {}
    for col in df.columns:
        cleaned = re.sub(r'[^A-Za-z0-9_]+', '_', col)
        count = seen.get(cleaned, 0)
        new_names[col] = f'{cleaned}_{count}' if count > 0 else cleaned
        seen[cleaned] = count + 1
    return df.rename(columns=new_names)

def build_customer_features(orders_df):
    orders_df = orders_df.copy()
    orders_df['delivery_date'] = pd.to_datetime(orders_df['deliverydate'], errors='coerce')
    orders_df['order_hour']    = orders_df['delivery_date'].dt.hour
    orders_df['is_weekend']    = orders_df['delivery_date'].dt.dayofweek >= 5
    orders_df['used_promo']    = orders_df['promocode'].notna().astype(int) if 'promocode' in orders_df.columns else 0
    orders_df['is_favorite']   = orders_df['isfavorite'].apply(
        lambda x: 1 if str(x).strip().lower() == 'yes' else 0) if 'isfavorite' in orders_df.columns else 0

    feat = orders_df.groupby('customer_id').agg(
        total_orders      = ('vendor_id', 'count'),
        unique_vendors    = ('vendor_id', 'nunique'),
        avg_spend         = ('grandtotal', 'mean'),
        avg_items         = ('itemcount', 'mean'),
        promo_usage_rate  = ('used_promo', 'mean'),
        favourite_rate    = ('is_favorite', 'mean'),
        preferred_hour    = ('order_hour', lambda x: x.mode()[0] if len(x) > 0 else 0),
        weekend_order_rate= ('is_weekend', 'mean'),
    ).reset_index()
    return feat

def run_prediction(test_customers_df, test_locations_df):
    # Normalise column names
    test_customers_df.columns = [c.lower().strip() for c in test_customers_df.columns]
    test_locations_df.columns = [c.lower().strip() for c in test_locations_df.columns]

    # Rename if needed
    if 'customerid' in test_customers_df.columns:
        test_customers_df = test_customers_df.rename(columns={'customerid': 'customer_id'})
    if 'customerid' in test_locations_df.columns:
        test_locations_df = test_locations_df.rename(columns={'customerid': 'customer_id'})

    # Gender encode
    test_customers_df['gender'] = test_customers_df['gender'].str.lower().str.strip() \
        .map({'male': 0, 'female': 1}).fillna(-1).astype(int)

    # Known vendors from training
    all_vendors = train_table['vendor_id'].unique()
    test_customers_ids = test_customers_df['customer_id'].unique()

    # Cross join
    pairs = pd.DataFrame(
        list(product(test_customers_ids, all_vendors)),
        columns=['customer_id', 'vendor_id']
    )

    # Customer features from training orders
    orders_renamed = orders.rename(columns={
        'customerid': 'customer_id',
        'vendorid':   'vendor_id',
        'grandtotal': 'grandtotal',
        'itemcount':  'itemcount',
    })
    cust_feat = build_customer_features(orders_renamed)

    # Vendor features from train_table
    vendor_feat = train_table.groupby('vendor_id').agg(
        vendor_total_orders  = ('vendor_id', 'count'),
        vendor_unique_custs  = ('customer_id', 'nunique'),
        vendor_avg_spend     = ('avg_spend', 'mean'),
        vendor_median_rating = ('vendor_median_rating', 'median'),
        vendor_rating_count  = ('vendor_rating_count', 'sum'),
        delivery_charge      = ('delivery_charge', 'first'),
        serving_distance     = ('serving_distance', 'first'),
        prepration_time      = ('prepration_time', 'first'),
        discount_percentage  = ('discount_percentage', 'first'),
        vendor_rating        = ('vendor_rating', 'first'),
        vendor_tag_name      = ('vendor_tag_name', 'first'),
    ).reset_index()

    # Encode vendor tag
    vendor_feat['vendor_tag_encoded'] = le.transform(
        vendor_feat['vendor_tag_name'].fillna('unknown')
        .where(vendor_feat['vendor_tag_name'].isin(le.classes_), 'unknown')
    )

    # Tag dummies
    tag_dummies = train_table[[c for c in train_table.columns if c.startswith('tag_')]].copy()
    tag_dummies['vendor_id'] = train_table['vendor_id']
    tag_by_vendor = tag_dummies.groupby('vendor_id').first().reset_index()

    # Merge everything
    test_table = pairs.merge(test_customers_df[['customer_id', 'gender']], on='customer_id', how='left')
    test_table = test_table.merge(cust_feat, on='customer_id', how='left')
    test_table = test_table.merge(vendor_feat.drop(columns=['vendor_tag_name'], errors='ignore'),
                                   on='vendor_id', how='left')
    test_table = test_table.merge(tag_by_vendor, on='vendor_id', how='left')

    # Build submission ID
    loc_map = test_locations_df.groupby('customer_id')['location_number'].first().to_dict() \
        if 'location_number' in test_locations_df.columns else {}
    test_table['location_number'] = test_table['customer_id'].map(loc_map).fillna(0).astype(int)
    test_table['CID X LOC_NUM X VENDOR'] = (
        test_table['customer_id'].astype(str) + ' X ' +
        test_table['location_number'].astype(str) + ' X ' +
        test_table['vendor_id'].astype(str)
    )

    drop_cols = ['customer_id', 'vendor_id', 'location_number',
                 'cv_order_count', 'cv_avg_spend', 'cv_last_order']
    X_test = test_table.drop(columns=drop_cols + ['CID X LOC_NUM X VENDOR'], errors='ignore')
    X_test = clean_col_names(X_test)
    X_test = X_test.reindex(columns=train_cols, fill_value=0)

    preds = model.predict_proba(X_test)[:, 1]
    submission = pd.DataFrame({
        'CID X LOC_NUM X VENDOR': test_table['CID X LOC_NUM X VENDOR'],
        'target': preds
    })
    return submission

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🍽️ RestaurantRec")
    st.caption("LightGBM · AUC 0.8997")
    st.divider()
    page = st.radio("Navigate", ["📊 EDA Dashboard", "🔮 Predict"])

# ══════════════════════════════════════════════════════════════════════════
# PAGE 1 — EDA Dashboard
# ══════════════════════════════════════════════════════════════════════════
if page == "📊 EDA Dashboard":
    st.title("📊 Exploratory Data Analysis")
    st.caption("Insights from the training dataset")

    # ── Row 1: KPIs ────────────────────────────────────────────────────────
    st.divider()
    k1, k2, k3, k4 = st.columns(4)
    total_pairs   = len(train_table)
    positive_rate = train_table['has_ordered'].mean() * 100
    n_customers   = train_table['customer_id'].nunique()
    n_vendors     = train_table['vendor_id'].nunique()

    k1.metric("Total pairs",       f"{total_pairs:,}")
    k2.metric("Positive rate",     f"{positive_rate:.2f}%")
    k3.metric("Unique customers",  f"{n_customers:,}")
    k4.metric("Unique vendors",    f"{n_vendors:,}")

    st.divider()

    # ── Row 2: Class imbalance + Gender split ──────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Class Imbalance")
        counts = train_table['has_ordered'].value_counts().reset_index()
        counts.columns = ['has_ordered', 'count']
        counts['label'] = counts['has_ordered'].map({0: 'Not Ordered', 1: 'Ordered'})
        fig = px.bar(counts, x='label', y='count',
                     color='label',
                     color_discrete_map={'Not Ordered': '#d4d1ca', 'Ordered': '#01696f'},
                     labels={'count': 'Count', 'label': ''},
                     text_auto=True)
        fig.update_layout(showlegend=False, plot_bgcolor='rgba(0,0,0,0)',
                          paper_bgcolor='rgba(0,0,0,0)', margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Gender Distribution")
        if 'gender' in customers.columns:
            gender_counts = customers['gender'].str.lower().str.strip().fillna('unknown') \
                .replace('?????', 'unknown').value_counts().reset_index()
            gender_counts.columns = ['gender', 'count']
            fig2 = px.pie(gender_counts, names='gender', values='count',
                          color_discrete_sequence=['#01696f', '#cedcd8', '#7a7974'],
                          hole=0.45)
            fig2.update_layout(margin=dict(t=10), paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig2, use_container_width=True)

    # ── Row 3: Orders by hour + Spend distribution ─────────────────────────
    st.divider()
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Orders by Hour of Day")
        if 'preferred_hour' in train_table.columns:
            pos_orders = train_table[train_table['has_ordered'] == 1]
            hour_counts = pos_orders['preferred_hour'].value_counts().sort_index().reset_index()
            hour_counts.columns = ['hour', 'orders']
            fig3 = px.bar(hour_counts, x='hour', y='orders',
                          labels={'hour': 'Hour', 'orders': 'Order Count'},
                          color_discrete_sequence=['#01696f'])
            fig3.update_layout(plot_bgcolor='rgba(0,0,0,0)',
                                paper_bgcolor='rgba(0,0,0,0)', margin=dict(t=10))
            st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.subheader("Avg Spend Distribution")
        if 'avg_spend' in train_table.columns:
            spend = train_table['avg_spend'].dropna()
            spend = spend[spend < spend.quantile(0.99)]
            fig4 = px.histogram(spend, nbins=50,
                                labels={'value': 'Avg Spend', 'count': 'Frequency'},
                                color_discrete_sequence=['#01696f'])
            fig4.update_layout(plot_bgcolor='rgba(0,0,0,0)',
                                paper_bgcolor='rgba(0,0,0,0)',
                                showlegend=False, margin=dict(t=10))
            st.plotly_chart(fig4, use_container_width=True)

    # ── Row 4: Top vendors + Vendor rating ────────────────────────────────
    st.divider()
    col5, col6 = st.columns(2)

    with col5:
        st.subheader("Top 15 Vendors by Orders")
        if 'vendor_total_orders' in train_table.columns:
            top_vendors = train_table.groupby('vendor_id')['vendor_total_orders'] \
                .first().nlargest(15).reset_index()
            top_vendors.columns = ['vendor_id', 'total_orders']
            top_vendors['vendor_id'] = top_vendors['vendor_id'].astype(str)
            fig5 = px.bar(top_vendors.sort_values('total_orders'),
                          x='total_orders', y='vendor_id', orientation='h',
                          labels={'total_orders': 'Orders', 'vendor_id': 'Vendor ID'},
                          color_discrete_sequence=['#01696f'])
            fig5.update_layout(plot_bgcolor='rgba(0,0,0,0)',
                                paper_bgcolor='rgba(0,0,0,0)', margin=dict(t=10))
            st.plotly_chart(fig5, use_container_width=True)

    with col6:
        st.subheader("Vendor Rating Distribution")
        if 'vendor_rating' in train_table.columns:
            ratings = train_table['vendor_rating'].dropna()
            fig6 = px.histogram(ratings, nbins=20,
                                labels={'value': 'Vendor Rating', 'count': 'Count'},
                                color_discrete_sequence=['#01696f'])
            fig6.update_layout(plot_bgcolor='rgba(0,0,0,0)',
                                paper_bgcolor='rgba(0,0,0,0)',
                                showlegend=False, margin=dict(t=10))
            st.plotly_chart(fig6, use_container_width=True)

    # ── Row 5: Feature importance image ───────────────────────────────────
    st.divider()
    st.subheader("Feature Importances (LightGBM)")
    try:
        st.image("outputs/feature_importance.png", use_column_width=True)
    except Exception:
        st.info("Place `outputs/feature_importance.png` in your project root to display this.")

    # ── Row 6: Promo & favourite rates ────────────────────────────────────
    st.divider()
    col7, col8 = st.columns(2)

    with col7:
        st.subheader("Promo Usage Rate")
        if 'promo_usage_rate' in train_table.columns:
            fig7 = px.histogram(train_table['promo_usage_rate'].dropna(),
                                nbins=30,
                                labels={'value': 'Promo Usage Rate'},
                                color_discrete_sequence=['#01696f'])
            fig7.update_layout(plot_bgcolor='rgba(0,0,0,0)',
                                paper_bgcolor='rgba(0,0,0,0)',
                                showlegend=False, margin=dict(t=10))
            st.plotly_chart(fig7, use_container_width=True)

    with col8:
        st.subheader("Favourite Rate")
        if 'favourite_rate' in train_table.columns:
            fig8 = px.histogram(train_table['favourite_rate'].dropna(),
                                nbins=30,
                                labels={'value': 'Favourite Rate'},
                                color_discrete_sequence=['#4f98a3'])
            fig8.update_layout(plot_bgcolor='rgba(0,0,0,0)',
                                paper_bgcolor='rgba(0,0,0,0)',
                                showlegend=False, margin=dict(t=10))
            st.plotly_chart(fig8, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════
# PAGE 2 — Predict
# ══════════════════════════════════════════════════════════════════════════
else:
    st.title("🔮 Generate Predictions")
    st.markdown("Upload your test CSVs and download the submission file.")

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**test_customers.csv**")
        customers_file = st.file_uploader("Upload test_customers.csv",
                                           type="csv", label_visibility="collapsed")
    with c2:
        st.markdown("**test_locations.csv**")
        locations_file = st.file_uploader("Upload test_locations.csv",
                                           type="csv", label_visibility="collapsed")

    if customers_file and locations_file:
        test_customers_df = pd.read_csv(customers_file)
        test_locations_df = pd.read_csv(locations_file)

        st.divider()
        p1, p2 = st.columns(2)
        with p1:
            st.markdown(f"**Customers loaded:** {len(test_customers_df):,} rows")
            st.dataframe(test_customers_df.head(5), use_container_width=True)
        with p2:
            st.markdown(f"**Locations loaded:** {len(test_locations_df):,} rows")
            st.dataframe(test_locations_df.head(5), use_container_width=True)

        st.divider()
        if st.button("▶ Run Predictions", type="primary", use_container_width=True):
            with st.spinner("Building feature table and running inference…"):
                submission = run_prediction(test_customers_df, test_locations_df)

            st.success(f"Done! {len(submission):,} predictions generated.")

            # Preview
            st.dataframe(submission.head(20), use_container_width=True)

            # Stats
            m1, m2, m3 = st.columns(3)
            m1.metric("Total rows",     f"{len(submission):,}")
            m2.metric("Mean score",     f"{submission['target'].mean():.4f}")
            m3.metric("High conf (>0.5)", f"{(submission['target'] > 0.5).sum():,}")

            # Score distribution
            fig_dist = px.histogram(submission['target'], nbins=50,
                                    title="Prediction Score Distribution",
                                    labels={'value': 'Score', 'count': 'Count'},
                                    color_discrete_sequence=['#01696f'])
            fig_dist.update_layout(showlegend=False,
                                   plot_bgcolor='rgba(0,0,0,0)',
                                   paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_dist, use_container_width=True)

            # Download
            csv_bytes = submission.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="⬇ Download submission.csv",
                data=csv_bytes,
                file_name="submission.csv",
                mime="text/csv",
                use_container_width=True
            )
    else:
        st.info("Upload both files above to get started.")