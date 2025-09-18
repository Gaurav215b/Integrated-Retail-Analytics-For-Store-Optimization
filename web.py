import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns


# Load Saved Files

@st.cache_data
def load_data():
    return pd.read_pickle("integrated_retail_data.pkl")

@st.cache_resource
def load_model():
    return joblib.load("Retail_model.pkl")   # updated filename

final_df = load_data()
model = load_model()

st.set_page_config(page_title="Retail Analytics", layout="wide")


# Sidebar Navigation

st.sidebar.title("📌 Navigation")
page = st.sidebar.radio("Go to", ["📌 Dashboard", "🔮 Prediction", "📊 Visualization"])


# Page 1: KPI Dashboard

if page == "📌 Dashboard":
    st.title("📊 Integrated Retail Analytics — Visualization Dashboard")
    st.header("Key Performance Indicators")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Revenue", f"${final_df['Weekly_Sales'].sum():,.0f}")
    col2.metric("Unique Stores", final_df['Store'].nunique())
    col3.metric("Unique Departments", final_df['Dept'].nunique())


# Page 2: Prediction

elif page == "🔮 Prediction":
    st.title("🔮 Predict Weekly Sales")

    
    col1, col2 = st.columns(2)

    with col1:
        store = st.selectbox("Store ID", sorted(final_df['Store'].unique()))
        dept = st.selectbox("Department", sorted(final_df['Dept'].unique()))
        size = st.slider("Store Size", int(final_df['Size'].min()), int(final_df['Size'].max()), step=500)
        type_encoded = st.selectbox("Store Type", options=[0,1,2], format_func=lambda x: {0:'A',1:'B',2:'C'}[x])
        is_holiday = st.radio("Is Holiday?", options=[0,1], format_func=lambda x: "Yes" if x==1 else "No")

    with col2:
        temperature = st.slider("Temperature (°F)", float(final_df['Temperature'].min()), 
                                float(final_df['Temperature'].max()), 70.0)
        fuel_price = st.slider("Fuel Price ($)", float(final_df['Fuel_Price'].min()), 
                               float(final_df['Fuel_Price'].max()), 3.0)
        cpi = st.slider("CPI", float(final_df['CPI'].min()), float(final_df['CPI'].max()), 200.0)
        unemployment = st.slider("Unemployment Rate", float(final_df['Unemployment'].min()), 
                                 float(final_df['Unemployment'].max()), 8.0)
        year = st.selectbox("Year", sorted(final_df['Year'].unique()))
        month = st.slider("Month", 1, 12, 6)
        week = st.slider("Week", 1, 53, 26)

    # Markdown inputs with sliders in a row
    st.subheader("Markdown Discounts")
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1: md1 = st.slider("MD1", 0.0, float(final_df['MarkDown1'].max()), 0.0, step=100.0)
    with m2: md2 = st.slider("MD2", 0.0, float(final_df['MarkDown2'].max()), 0.0, step=100.0)
    with m3: md3 = st.slider("MD3", 0.0, float(final_df['MarkDown3'].max()), 0.0, step=100.0)
    with m4: md4 = st.slider("MD4", 0.0, float(final_df['MarkDown4'].max()), 0.0, step=100.0)
    with m5: md5 = st.slider("MD5", 0.0, float(final_df['MarkDown5'].max()), 0.0, step=100.0)

    # Prediction button
    if st.button("Predict Sales"):
        input_data = pd.DataFrame([[
            store, dept, size, type_encoded, temperature, fuel_price, cpi, unemployment, 
            is_holiday, md1, md2, md3, md4, md5, year, month, week
        ]], columns=['Store','Dept','Size','Type_Encoded','Temperature','Fuel_Price','CPI',
                     'Unemployment','IsHoliday','MarkDown1','MarkDown2','MarkDown3','MarkDown4',
                     'MarkDown5','Year','Month','Week'])
        
        prediction = model.predict(input_data)[0]
        st.success(f"Predicted Weekly Sales: ${prediction:,.2f}")


# Page 3: Visualization

elif page == "📊 Visualization":
    st.title("📊 Data Visualizations")

    # Layout: side by side charts
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Weekly Sales Trend")
        weekly_sales_overall = final_df.groupby("Date")["Weekly_Sales"].sum().reset_index()
        fig, ax = plt.subplots(figsize=(7,4))
        ax.plot(weekly_sales_overall["Date"], weekly_sales_overall["Weekly_Sales"], color="royalblue")
        ax.set_title("Sales Trend")
        ax.set_xlabel("Date")
        ax.set_ylabel("Sales")
        st.pyplot(fig)

    with col2:
        st.subheader("Holiday Impact")
        holiday_sales = final_df.groupby("IsHoliday")["Weekly_Sales"].sum().reset_index()
        fig, ax = plt.subplots(figsize=(6,4))
        sns.barplot(x="IsHoliday", y="Weekly_Sales", data=holiday_sales, ax=ax, palette="viridis")
        ax.set_title("Holiday vs Non-Holiday")
        ax.set_xticklabels(["Non-Holiday", "Holiday"])
        st.pyplot(fig)

    # Full width correlation heatmap
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(8,6))
    corr = final_df[['Weekly_Sales','Size','Temperature','Fuel_Price','CPI','Unemployment',
                     'MarkDown1','MarkDown2','MarkDown3','MarkDown4','MarkDown5']].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax, cbar=True)
    ax.set_title("Correlation Heatmap")
    st.pyplot(fig)
