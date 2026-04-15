import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

st.title("Machine Learning-Based Analysis of Gender Inequality in Education and Employment")

st.write("This project analyzes gender disparities in education and employment using the Adult Income Dataset.")

# Load data
df = pd.read_excel(r"C:\Users\mogil\Downloads\gender.xlsx")

# Fix column names
df.columns = df.columns.str.lower().str.replace(' ', '-', regex=False).str.replace('.', '-', regex=False).str.replace('_', '-', regex=False)

# Preprocessing
df.replace("?", np.nan, inplace=True)
df.dropna(inplace=True)
df['income'] = df['income'].apply(lambda x: 1 if '>50K' in str(x) else 0)

# Encode for ML
from sklearn.preprocessing import LabelEncoder
le_dict = {}
df_ml = df.copy()
for col in df_ml.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df_ml[col] = le.fit_transform(df_ml[col])
    le_dict[col] = le

# Train model
X = df_ml.drop('income', axis=1)
y = df_ml['income']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Create tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Data Overview", "EDA", "ML Model", "Predictions", "Insights & Conclusions"])

with tab1:
    st.header("Data Overview")
    st.write("Columns:", df.columns.tolist())
    st.write("Data shape:", df.shape)
    st.dataframe(df.head())
    st.write("After dropping NaN, shape:", df.shape)

with tab2:
    st.header("Exploratory Data Analysis")
    
    # Plot 1: Income Distribution by Gender
    plt.figure(figsize=(6,4))
    sns.countplot(x='sex', hue='income', data=df)
    plt.title("Income Distribution by Gender")
    st.pyplot(plt)
    
    # Plot 2: Education Level by Gender
    plt.figure(figsize=(10,5))
    sns.countplot(y='education', hue='sex', data=df, order=df['education'].value_counts().index)
    plt.title("Education Level by Gender")
    st.pyplot(plt)
    
    # Plot 3: Average Working Hours by Gender
    df.groupby('sex')['hours-per-week'].mean().plot(kind='bar')
    plt.title("Average Working Hours by Gender")
    plt.ylabel("Hours per Week")
    st.pyplot(plt)
    
    # Plot 4: Occupation Distribution by Gender
    plt.figure(figsize=(12,6))
    sns.countplot(y='occupation', hue='sex', data=df)
    plt.title("Occupation Distribution by Gender")
    st.pyplot(plt)
    
    # Plot 5: Education and Income by Gender
    edu_income = df.groupby(['education','sex'])['income'].mean().unstack()
    edu_income.plot(kind='bar', figsize=(12,6))
    plt.title("Income Proportion by Education and Gender")
    st.pyplot(plt)
    
    # Plot 6: Income Probability by Education and Gender
    edu_income.plot(kind='bar', figsize=(12,6))
    plt.title("Income Probability by Education and Gender")
    plt.ylabel("Probability of >50K")
    st.pyplot(plt)
    
    # Plot 7: Income Probability by Occupation and Gender
    occ_income = df.groupby(['occupation','sex'])['income'].mean().unstack()
    occ_income.plot(kind='bar', figsize=(12,6))
    plt.title("Income Probability by Occupation and Gender")
    plt.ylabel("Probability of >50K")
    st.pyplot(plt)

with tab3:
    st.header("ML Model")
    
    pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, pred)
    st.write(f"Random Forest Model Accuracy: {accuracy:.4f}")
    
    # Feature Importance
    importance = pd.Series(model.feature_importances_, index=X.columns)
    plt.figure(figsize=(10,6))
    importance.sort_values(ascending=False).plot(kind='bar')
    plt.title("Feature Importance")
    st.pyplot(plt)
    
    # Model without gender
    X2 = df_ml.drop(['income','sex'], axis=1)
    X_train2, X_test2, y_train2, y_test2 = train_test_split(X2, y, test_size=0.2, random_state=42)
    model2 = DecisionTreeClassifier(max_depth=5)
    model2.fit(X_train2, y_train2)
    pred2 = model2.predict(X_test2)
    accuracy2 = accuracy_score(y_test2, pred2)
    st.write(f"Decision Tree Accuracy without gender: {accuracy2:.4f}")

with tab4:
    st.header("Predictions")
    
    st.write("Enter the details below to predict if the income is >$50K:")
    
    # Inputs
    age = st.slider("Age", 18, 90, 30)
    sex = st.selectbox("Sex", df['sex'].unique())
    education = st.selectbox("Education", df['education'].unique())
    occupation = st.selectbox("Occupation", df['occupation'].unique())
    workclass = st.selectbox("Workclass", df['workclass'].unique())
    hours_per_week = st.slider("Hours per Week", 1, 99, 40)
    
    if st.button("Predict"):
        # Create input df
        input_data = pd.DataFrame({
            'age': [age],
            'sex': [sex],
            'education': [education],
            'occupation': [occupation],
            'workclass': [workclass],
            'hours-per-week': [hours_per_week]
        })
        
        # Encode
        for col in input_data.select_dtypes(include='object').columns:
            if col in le_dict:
                input_data[col] = le_dict[col].transform(input_data[col])
        
        # Predict
        prediction = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0]
        
        if prediction == 1:
            st.success(f"Predicted Income: >$50K (Probability: {prob[1]:.2f})")
        else:
            st.info(f"Predicted Income: <=$50K (Probability: {prob[0]:.2f})")

with tab5:
    st.header("Insights & Conclusions")
    
    st.subheader("Key Findings on Gender Inequality")
    
    male_income = df[df['sex'] == 'Male']['income'].mean()
    female_income = df[df['sex'] == 'Female']['income'].mean()
    
    st.write(f"- **Income Disparity:** {male_income:.1%} of men earn >50K compared to {female_income:.1%} of women.")
    st.write("- **Education Gaps:** Women are underrepresented in higher education levels like 'Doctorate' and 'Prof-school'.")
    st.write("- **Occupational Segregation:** Women dominate roles like 'Adm-clerical' and 'Other-service', while men are overrepresented in 'Craft-repair' and 'Transport-moving'.")
    
    avg_hours_male = df[df['sex'] == 'Male']['hours-per-week'].mean()
    avg_hours_female = df[df['sex'] == 'Female']['hours-per-week'].mean()
    st.write(f"- **Working Hours:** Men work an average of {avg_hours_male:.1f} hours/week vs {avg_hours_female:.1f} for women.")
    
    st.subheader("Machine Learning Insights")
    
    pred = model.predict(X_test)
    accuracy_rf = accuracy_score(y_test, pred)
    X2 = df_ml.drop(['income','sex'], axis=1)
    X_train2, X_test2, y_train2, y_test2 = train_test_split(X2, y, test_size=0.2, random_state=42)
    model2 = DecisionTreeClassifier(max_depth=5)
    model2.fit(X_train2, y_train2)
    pred2 = model2.predict(X_test2)
    accuracy_dt = accuracy_score(y_test2, pred2)
    
    st.write(f"- **Model Accuracy:** Decision Tree: {accuracy_dt:.3f}, Random Forest: {accuracy_rf:.3f}")
    st.write("- **Bias in Predictions:** Gender is a significant predictor, reflecting systemic inequalities in the data.")
    st.write("- **Feature Importance:** Age, education, and hours worked are top predictors, but gender's influence highlights discrimination.")
    
    st.subheader("Recommendations")
    
    st.write("• **Promote Equal Education:** Increase access to STEM and higher education for women.")
    st.write("• **Address Workplace Bias:** Implement equal pay policies and reduce occupational segregation.")
    st.write("• **ML Fairness:** Use debiased datasets and fairness-aware algorithms for future models.")
    st.write("• **Further Research:** Investigate intersectional factors like race and socioeconomic status.")
    
    st.write("**Conclusion:** This analysis reveals systemic gender inequalities in education and employment. ML models trained on biased data can perpetuate these disparities, emphasizing the need for ethical AI practices.")
