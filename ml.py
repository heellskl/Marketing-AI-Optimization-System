import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import (
    accuracy_score, roc_auc_score, confusion_matrix, 
    precision_score, recall_score, silhouette_score,
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.impute import SimpleImputer
from mpl_toolkits.mplot3d import Axes3D
# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Marketing AI Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. DATA LOADING & PROCESSING ---
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("marketing_dataset.csv")
    except FileNotFoundError:
        return None
    
    # 1. Basic Cleaning
    df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], dayfirst=True, errors='coerce')
    df['Year_Birth'] = pd.to_numeric(df['Year_Birth'], errors='coerce')
    df['Income'] = pd.to_numeric(df['Income'], errors='coerce')
    df['Income'] = df['Income'].fillna(df['Income'].median())
    
    # 2. Feature Engineering
    df['Age'] = 2025 - df['Year_Birth']
    df = df[df['Age'] < 100]  # Remove outliers
    
    # Spending columns
    spend_cols = ['MntWines','MntFruits','MntMeatProducts','MntFishProducts','MntSweetProducts','MntGoldProds']
    df['TotalSpend'] = df[spend_cols].sum(axis=1)
    
    # Purchase columns
    purchase_cols = ['NumDealsPurchases','NumWebPurchases','NumCatalogPurchases','NumStorePurchases']
    df['TotalPurchases'] = df[purchase_cols].sum(axis=1)
    
    df['Children'] = df['Kidhome'] + df['Teenhome']
    
    # Tenure
    df['CustomerTenure'] = (df['Dt_Customer'].max() - df['Dt_Customer']).dt.days
    
    # Avg Purchase Value
    df['AvgPurchaseValue'] = np.where(df['TotalPurchases'] > 0, df['TotalSpend'] / df['TotalPurchases'], 0)
    
    if 'NumWebVisitsMonth' in df.columns:
        df['ConversionRate'] = np.where(df['NumWebVisitsMonth'] > 0, df['TotalPurchases'] / df['NumWebVisitsMonth'], 0)
    
    # 3. Recency & Outliers
    df['Recency'] = pd.to_numeric(df['Recency'], errors='coerce').fillna(0)
    
    # Clean copy for visuals
    df_clean = df.copy()
    for col in ['Income', 'TotalSpend', 'AvgPurchaseValue']:
         Q99 = df_clean[col].quantile(0.99)
         df_clean[col] = np.clip(df_clean[col], 0, Q99)
    
    return df_clean

df = load_data()

if df is None:
    st.error("File 'marketing_dataset.csv' not found. Please upload it to the project folder.")
    st.stop()

# --- 3. SIDEBAR NAVIGATION ---
with st.sidebar:
    # Иконка маркетинга / целевой аудитории
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=100)
    st.title("Navigation")
    page = st.radio("Go to:", 
        ["Home (Project Info)", 
         "1. Segmentation (K-Means)", 
         "2. Prediction (Random Forest)",
         "3. Forecasting (Regression)"]
    )
# --- 4. PAGE: HOME ---
if page == "Home (Project Info)":
    st.title("Marketing AI Optimization System")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### Business Problem
        The company is losing money on inefficient marketing campaigns. 
        Conversion rates are low because we send the same offers to everyone.

        ### Our Solution
        We implemented 3 Machine Learning models:
        1.  **Segmentation (K-Means):** To understand customer groups (VIP, Budget, New).
        2.  **Classification (Random Forest):** To predict who will accept an offer.
        3.  **Regression (Random Forest):** To forecast the `TotalSpend` (LTV) of a customer.

        ### Business Impact
        * **Reduce Costs** by 30% (stop spamming people who won't buy).
        * **Increase Revenue** by targeting VIP customers with high predicted spend.
        """)
        st.success("Data Loaded Successfully: 2,240 customers analyzed.")
    
    with col2:
        st.metric(label="Total Customers", value=len(df))
        st.metric(label="Avg Income", value=f"${df['Income'].mean():,.0f}")
        st.metric(label="Avg Spend", value=f"${df['TotalSpend'].mean():,.0f}")

# --- 5. PAGE: MODEL 1 (K-MEANS) ---
elif page == "1. Segmentation (K-Means)":
    st.header("Customer Segmentation (Unsupervised Learning)")
    
    features_kmeans = ['Age', 'Income', 'Recency', 'TotalSpend',
                       'TotalPurchases', 'Children', 'CustomerTenure', 
                       'AvgPurchaseValue', 'NumWebVisitsMonth', 'ConversionRate']
    
    X = df[features_kmeans].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    k_opt = st.sidebar.slider("Select Number of Clusters (k)", 2, 8, 3)
    
    # Train & Sort
    kmeans = KMeans(n_clusters=k_opt, random_state=42, n_init=10)
    raw_labels = kmeans.fit_predict(X_scaled)
    
    temp_df = pd.DataFrame({'Raw': raw_labels, 'Spend': df.loc[X.index, 'TotalSpend']})
    spend_means = temp_df.groupby('Raw')['Spend'].mean().sort_values()
    mapping = {raw: sorted_id for sorted_id, raw in enumerate(spend_means.index)}
    sorted_labels = np.array([mapping[l] for l in raw_labels])
    
    df_clus = df.loc[X.index].copy()
    df_clus['Cluster'] = sorted_labels
    
    tab1, tab2, tab3, tab4 = st.tabs(["Optimization", "2D Visuals", "3D Visuals", "Business Profiles"])
    
    with tab1:
        st.subheader("Finding the Best 'k'")
        inertia, sil_scores, k_values = [], [], list(range(2, 11))
        for k in k_values:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            lbs = km.fit_predict(X_scaled)
            inertia.append(km.inertia_)
            sil_scores.append(silhouette_score(X_scaled, lbs))
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(k_values, inertia, 'bo-', markerfacecolor='red'); ax1.set_title('Elbow Method'); ax1.set_ylabel('Inertia'); ax1.grid(True, alpha=0.3)
        ax2.plot(k_values, sil_scores, 'go-', markerfacecolor='blue'); ax2.set_title('Silhouette Score'); ax2.set_ylabel('Score'); ax2.grid(True, alpha=0.3)
        st.pyplot(fig)

    with tab2:
        st.subheader("Cluster Analysis")
        st.markdown("##### 1. Total Spend vs Avg Purchase Value (with Centroids)")
        fig_cust, ax_cust = plt.subplots(figsize=(10, 6))
        scatter = ax_cust.scatter(df_clus['TotalSpend'], df_clus['AvgPurchaseValue'],
                             c=df_clus['Cluster'], cmap='Set2', s=60, alpha=0.8,
                             edgecolors='white', linewidth=0.5)
        for cluster in range(k_opt):
            cluster_data = df_clus[df_clus['Cluster'] == cluster]
            ax_cust.scatter(cluster_data['TotalSpend'].mean(), cluster_data['AvgPurchaseValue'].mean(),
                       s=300, marker='X', color='red', edgecolors='black',
                       linewidth=2, label=f'Centroid {cluster}' if cluster == 0 else "")
        plt.colorbar(scatter, label='Cluster', ax=ax_cust)
        ax_cust.set_xlabel('Total Spend'); ax_cust.set_ylabel('Avg Purchase Value'); ax_cust.grid(True, alpha=0.3)
        ax_cust.legend()
        st.pyplot(fig_cust)
        
        st.markdown("##### 2. Detailed Grid")
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        colors = plt.cm.Set2(np.linspace(0, 1, k_opt))
        cluster_sizes = df_clus['Cluster'].value_counts().sort_index()
        axes[0, 0].bar(cluster_sizes.index, cluster_sizes.values, color=colors, edgecolor='black'); axes[0, 0].set_title('Cluster Sizes')
        axes[0, 1].scatter(df_clus['Age'], df_clus['Income'], c=df_clus['Cluster'], cmap='Set2', alpha=0.6); axes[0, 1].set_title('Income vs Age')
        sns.heatmap(df_clus.groupby('Cluster')[['Age', 'Income', 'TotalSpend', 'Recency']].mean().T, cmap='YlOrRd', annot=True, fmt='.0f', ax=axes[1, 0]); axes[1, 0].set_title('Heatmap')
        axes[1, 1].boxplot([df_clus[df_clus['Cluster'] == i]['TotalPurchases'] for i in range(k_opt)], patch_artist=True); axes[1, 1].set_title('Purchases Dist')
        st.pyplot(fig)

    with tab3:
        st.subheader("3D Visualization")
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        sc = ax.scatter(df_clus['Income'], df_clus['TotalSpend'], df_clus['AvgPurchaseValue'], c=df_clus['Cluster'], cmap='Set2', s=40)
        ax.set_xlabel('Income'); ax.set_ylabel('Total Spend'); ax.set_zlabel('Avg Value')
        st.pyplot(fig)

    with tab4:
        st.subheader("1. Business Profile")
        summary = df_clus.groupby('Cluster').agg({'Income':'mean','Age':'mean','TotalSpend':'mean','AvgPurchaseValue':'mean','TotalPurchases':'mean','Children':'mean'}).round(1)
        summary['Customers'] = df_clus['Cluster'].value_counts()
        summary['Percentage'] = (summary['Customers'] / len(df_clus) * 100).round(1)
        def get_name(idx, max_k):
            if idx == 0: return "Low Activity"
            elif idx == max_k - 1: return "Premium / VIP"
            else: return "Medium Activity"
        summary['Segment'] = [get_name(i, k_opt) for i in summary.index]
        st.table(summary[['Segment', 'Customers', 'Percentage', 'Income', 'TotalSpend', 'AvgPurchaseValue', 'Age', 'Children']])
        
        st.markdown("---")
        st.subheader("2. Recommendation System")
        for idx, row in summary.iterrows():
            segment = row['Segment']
            if "Low" in segment: st.warning(f"**{segment}**: Budget conscious.\n**Action:** Send discount coupons & 'We miss you' emails.")
            elif "Premium" in segment: st.success(f"**{segment}**: High value VIPs.\n**Action:** Assign personal manager, exclusive products, VIP events.")
            else: st.info(f"**{segment}**: Average spenders.\n**Action:** Cross-sell items & volume discounts.")

# --- 6. PAGE: MODEL 2 (CLASSIFICATION) ---
elif page == "2. Prediction (Random Forest)":
    st.header("Campaign Response Prediction (Supervised)")
    st.markdown("**Goal:** Predict if a customer will accept the offer (Response = 1).")
    
    cat_cols = ["Education", "Marital_Status"]
    drop_cols = ["Response", "Dt_Customer", "ID", "Cluster", "Z_CostContact", "Z_Revenue"]
    all_features = [c for c in df.columns if c not in drop_cols]
    
    X = df[all_features]
    y = df["Response"]
    num_cols = [c for c in X.columns if c not in cat_cols]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(drop="first", handle_unknown='ignore'))]), cat_cols)
    ])
    
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=1, min_samples_split=2, random_state=42, class_weight="balanced")
    pipe = Pipeline([("preprocessor", preprocessor), ("model", rf)])
    
    with st.spinner("Training Random Forest..."):
        pipe.fit(X_train, y_train)
        
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    
    tab1, tab2, tab3, tab4 = st.tabs(["Metrics", "Learning Curve", "Feature Importance", "Live Prediction"])
    
    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.3f}")
        c2.metric("Precision", f"{precision_score(y_test, y_pred):.3f}")
        c3.metric("Recall", f"{recall_score(y_test, y_pred):.3f}")
        c4.metric("ROC-AUC", f"{roc_auc_score(y_test, y_prob):.3f}")
        st.write("Confusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax); st.pyplot(fig)

    with tab2:
        train_sizes, train_scores, test_scores = learning_curve(pipe, X_train, y_train, cv=3, scoring='roc_auc', train_sizes=np.linspace(0.1, 1.0, 5), n_jobs=-1)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(train_sizes, np.mean(train_scores, axis=1), 'o-', label='Train AUC')
        ax.plot(train_sizes, np.mean(test_scores, axis=1), 'o-', label='Validation AUC')
        ax.set_xlabel("Training Size"); ax.set_ylabel("ROC-AUC"); ax.legend(); ax.grid(True); st.pyplot(fig)

    with tab3:
        try:
            cat_names = pipe.named_steps["preprocessor"].named_transformers_["cat"]["onehot"].get_feature_names_out(cat_cols)
            feats = num_cols + list(cat_names)
            imps = pipe.named_steps["model"].feature_importances_
            feat_imp = pd.Series(imps, index=feats).sort_values(ascending=False).head(10)
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.barplot(x=feat_imp.values, y=feat_imp.index, ax=ax, palette='viridis'); st.pyplot(fig)
        except: st.warning("Feature importance unavailable.")

    with tab4:
        st.subheader("Predict Response (Will they buy?)")
        c1, c2, c3 = st.columns(3)
        with c1: inc = st.number_input("Income ($)", 0, 200000, 50000); kids = st.number_input("Kidhome", 0, 5, 1)
        with c2: edu = st.selectbox("Education", ["Graduation", "PhD", "Master", "Basic", "2n Cycle"]); mar = st.selectbox("Marital", ["Single", "Married", "Together", "Divorced", "Widow"])
        with c3: rec = st.slider("Recency", 0, 100, 10); web = st.slider("WebVisits", 0, 30, 4); wines = st.number_input("Wines", 0, 5000, 200); meat = st.number_input("Meat", 0, 5000, 100)
        
        if st.button("Predict"):
            new_client = pd.DataFrame({"Year_Birth": [1985], "Education": [edu], "Marital_Status": [mar], "Income": [inc], "Kidhome": [kids], "Teenhome": [0], "Recency": [rec], "MntWines": [wines], "MntFruits": [50], "MntMeatProducts": [meat], "MntFishProducts": [50], "MntSweetProducts": [20], "MntGoldProds": [10], "NumDealsPurchases": [3], "NumWebPurchases": [5], "NumCatalogPurchases": [2], "NumStorePurchases": [3], "NumWebVisitsMonth": [web], "AcceptedCmp1": [0], "AcceptedCmp2": [0], "AcceptedCmp3": [0], "AcceptedCmp4": [0], "AcceptedCmp5": [0], "Complain": [0]})
            new_client["Age"] = 40; new_client["TotalSpend"] = wines+meat+130; new_client["TotalPurchases"] = 13; new_client["AvgPurchaseValue"] = new_client["TotalSpend"]/14; new_client["Children"] = kids; new_client["ConversionRate"] = 13/(web+1); new_client["CustomerTenure"] = 3000
            
            # Predict using same columns as training (Z_ cols already dropped)
            new_X = new_client[X.columns]
            
            prob = pipe.predict_proba(new_X)[0][1]
            if prob > 0.5: st.success(f"WILL ACCEPT (Prob: {prob:.2f})")
            else: st.error(f"WILL DECLINE (Prob: {prob:.2f})")

# --- 7. PAGE: MODEL 3 (REGRESSION) ---
elif page == "3. Forecasting (Regression)":
    st.header("Total Spend Forecasting (Regression)")
    st.markdown("**Goal:** Predict exactly how much a customer will spend (`TotalSpend`).")
    
    target = "TotalSpend"
    features_reg = [
        "Year_Birth", "Education", "Marital_Status", "Income", "Kidhome", "Teenhome", "Recency", 
        "MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds",
        "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases", "NumWebVisitsMonth",
        "Age", "TotalPurchases", "Children"
    ]
    X_reg = df[features_reg]
    y_reg = df[target]
    
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
    
    cat_cols_reg = ["Education", "Marital_Status"]
    preprocessor_reg = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols_reg)],
        remainder="passthrough"
    )
    
    rf_reg = RandomForestRegressor(max_depth=15, n_estimators=300, min_samples_leaf=1, random_state=42)
    pipe_reg = Pipeline(steps=[("preprocessor", preprocessor_reg), ("regressor", rf_reg)])
    
    with st.spinner("Training Regression Model..."):
        pipe_reg.fit(X_train_r, y_train_r)
        
    y_pred_r = pipe_reg.predict(X_test_r)
    
    tab1, tab2, tab3 = st.tabs(["Metrics & Plot", "Learning Curve", "Live Forecast"])
    
    with tab1:
        st.subheader("Model Performance")
        c1, c2, c3 = st.columns(3)
        c1.metric("R2 Score", f"{r2_score(y_test_r, y_pred_r):.4f}", help="Close to 1.0 is best")
        c2.metric("MAE", f"${mean_absolute_error(y_test_r, y_pred_r):.2f}", help="Avg error in dollars")
        c3.metric("RMSE", f"${np.sqrt(mean_squared_error(y_test_r, y_pred_r)):.2f}")
        
        st.markdown("##### True vs Predicted TotalSpend")
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(y_test_r, y_pred_r, alpha=0.6, color='purple')
        ax.plot([y_test_r.min(), y_test_r.max()], [y_test_r.min(), y_test_r.max()], 'r--', lw=2)
        ax.set_xlabel("True TotalSpend"); ax.set_ylabel("Predicted TotalSpend"); ax.set_title("Prediction Accuracy (Perfect = Red Line)")
        st.pyplot(fig)

    with tab2:
        st.subheader("Learning Curve")
        train_sizes, train_scores, test_scores = learning_curve(pipe_reg, X_reg, y_reg, cv=3, scoring='r2', train_sizes=np.linspace(0.1, 1.0, 5), n_jobs=-1)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(train_sizes, np.mean(train_scores, axis=1), 'o-', label='Train R2')
        ax.plot(train_sizes, np.mean(test_scores, axis=1), 'o-', label='Validation R2')
        ax.set_xlabel("Training Size"); ax.set_ylabel("R2 Score"); ax.legend(); ax.grid(True)
        st.pyplot(fig)

    with tab3:
        st.subheader("Forecast Customer Value")
        c1, c2 = st.columns(2)
        with c1: inc_r = st.number_input("Income ($)", 0, 200000, 70000, key="inc_r"); wines_r = st.number_input("Wines ($)", 0, 5000, 300, key="wines_r")
        with c2: meat_r = st.number_input("Meat ($)", 0, 5000, 200, key="meat_r"); store_r = st.number_input("Store Purchases", 0, 30, 5, key="store_r")
            
        if st.button("Forecast Spend"):
            new_data = X_reg.iloc[0:1].copy()
            new_data['Income'] = inc_r; new_data['MntWines'] = wines_r; new_data['MntMeatProducts'] = meat_r; new_data['NumStorePurchases'] = store_r
            new_data['TotalPurchases'] = store_r + 5
            pred_val = pipe_reg.predict(new_data)[0]
            st.success(f"Predicted Total Spend: **${pred_val:,.2f}**")
