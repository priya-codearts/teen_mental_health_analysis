import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Load data
@st.cache_data
def load_data():
    return pd.read_csv("Teen_Mental_Health_Dataset.csv")

df = load_data()

# Title
st.title("🧠 Social Media Impact on Teen Mental Health")
st.write("Analyzing how social media affects sleep, stress and anxiety in teenagers")

# Sidebar filters
st.sidebar.title("Filters")
gender = st.sidebar.selectbox("Gender", ["All", "Male", "Female"])
platform = st.sidebar.selectbox("Platform", ["All", "Instagram", "TikTok", "Both"])

# Apply filters
filtered_df = df.copy()
if gender != "All":
    filtered_df = filtered_df[filtered_df["gender"] == gender.lower()]
if platform != "All":
    filtered_df = filtered_df[filtered_df["platform_usage"] == platform]

# Show data
st.subheader("Dataset Overview")
st.write("Total Records:", len(filtered_df))
st.dataframe(filtered_df.head(10))

# Chart 1
st.subheader("Which Platform Users Have Highest Stress?")
fig1, ax1 = plt.subplots(figsize=(8,5))
sns.barplot(x="platform_usage", y="stress_level", data=filtered_df, ax=ax1)
ax1.set_xlabel("Platform")
ax1.set_ylabel("Stress Level")
st.pyplot(fig1)

# Chart 2
st.subheader("Does Less Sleep = More Anxiety?")
fig2, ax2 = plt.subplots(figsize=(8,5))
sns.scatterplot(x="sleep_hours", y="anxiety_level", data=filtered_df, ax=ax2)
st.pyplot(fig2)

# Chart 3
st.subheader("Correlation Heatmap")
fig3, ax3 = plt.subplots(figsize=(10,6))
sns.heatmap(filtered_df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax3)
st.pyplot(fig3)

# ML Model
st.subheader("🤖 Depression Risk Predictor")
st.write("Enter details below to check depression risk:")

col1, col2, col3 = st.columns(3)
with col1:
    stress = st.slider("Stress Level", 1, 10, 5)
    anxiety = st.slider("Anxiety Level", 1, 10, 5)
with col2:
    sleep = st.slider("Sleep Hours", 1, 12, 7)
    addiction = st.slider("Addiction Level", 1, 10, 5)
with col3:
    social_hours = st.slider("Daily Social Media Hours", 1, 12, 4)
    academics = st.slider("Academic Performance", 1, 10, 7)

# Train model
X = df[["stress_level","anxiety_level","sleep_hours",
        "addiction_level","daily_social_media_hours","academic_performance"]]
y = df["depression_label"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

if st.button("Check Risk"):
    prediction = model.predict([[stress, anxiety, sleep, addiction, social_hours, academics]])
    if prediction[0] == 1:
        st.error("⚠️ High Risk of Depression Detected")
    else:
        st.success("✅ Low Risk of Depression")