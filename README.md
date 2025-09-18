📊 Integrated Retail Analytics
 Project Overview

This project focuses on retail analytics by combining sales, store, and economic datasets to uncover business insights and predict weekly sales. It integrates Exploratory Data Analysis (EDA), Machine Learning (Regression), and an interactive Streamlit application for decision-making support.

🎯 Problem Statement

Retailers often struggle with:

Identifying patterns in sales across different stores and departments.

Measuring the impact of external factors such as holidays, CPI, unemployment, and markdowns.

Predicting future sales for effective inventory management, staffing, and promotional strategies.

 The problem is: How can we analyze historical sales and external factors to uncover key business insights and accurately predict weekly sales across stores and departments?

🔑 Objectives

Perform data preprocessing & feature engineering.

Conduct EDA and visualization to identify trends and correlations.

Build a regression model for sales forecasting.

Deploy results in a Streamlit dashboard with three modules:

Dashboard Page – KPIs like total revenue, stores, and departments.

Prediction Page – User input form for sales forecasting.

Visualization Page – Sales trends, holiday impacts, and correlation heatmap.

 Tech Stack

Programming Language: Python 

Libraries: Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib

Modeling: Linear Regression (baseline)

Deployment: Streamlit


Dataset:-  https://drive.google.com/drive/folders/1RQGJ_xy8CaY3Bw4CbmIWTJu0YQ0oEV6L

Integrated_Retail_Analytics/

│── data/
│   ├── sales data-set.csv
│   ├── Features data set.csv
│   ├── stores data-set.csv
│
│── notebooks/
│   ├── Retail_EDA.ipynb        # EDA and preprocessing
│   ├── Retail_Modeling.ipynb   # Model training & evaluation
│
│── app/
│   ├── app.py                  # Streamlit app
│   ├── integrated_retail_data.pkl
│   ├── Retail_model.pkl
│
│── README.md



How to Run the Project

Clone the repository

git clone https://github.com/gaurav215b/Integrated_Retail_Analytics.git
cd Integrated_Retail_Analytics


 Install dependencies

pip install -r requirements.txt

Run the Streamlit app

streamlit run app/app.py


Future Enhancements

Implement Random Forest / XGBoost for better accuracy.

Add time-series forecasting (ARIMA, Prophet).

Include RFM-based customer segmentation.

Enhance dashboard with interactive filters (store-level / department-level).

👤 Contribution

Project Type – Regression + EDA

Contribution – Individual

🙌 Acknowledgements

This project is inspired by real-world retail datasets and demonstrates how data science and machine learning can empower the retail industry with data-driven decision-making.
