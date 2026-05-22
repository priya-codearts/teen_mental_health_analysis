import pandas as pd 

df = pd.read_csv("Teen_Mental_Health_Dataset.csv")

print("Rows and columns:",df.shape)
print()
print("First 5 Rows:")
print(df.head())
print()
print("Basic Statistics:")
print(df.describe())

import matplotlib.pyplot as plt
import seaborn as sns
#Chart1 - Platform VS Stress Level
plt.figure(figsize=(8,5))
sns.barplot(x="platform_usage",y="stress_level",data=df)
plt.title("Which platform users have Highest Stress?")
plt.xlabel("Platform")
plt.ylabel("Stress Level")
plt.savefig("Chart1_Platform_Stress.png")
plt.show()
print("Chart 1 done!")
#Chart2 - Sleep Housrs VS Anxiety Level
plt.figure(figsize=(8,5))
sns.scatterplot(x="sleep_hours", y="anxiety_level",data=df)
plt.title("Does Less Sleep = More Anxiety?")
plt.xlabel("Sleep Hours")
plt.ylabel("Anxiety Level")
plt.savefig("chart2_sleep_anxiety.png")
plt.show()
print("Chart 2 done!")
#Chart3 - Social Medai Hours VS Academic Performance
plt.figure(figsize=(8,5))
sns.scatterplot(x="daily_social_media_hours", y="academic_performance",data=df)
plt.title("Daily Social Media Hurt Academics?")
plt.xlabel("Daily Social Media Hours")
plt.ylabel("Academic Performance")
plt.savefig("Chart3_socialmedia_academics.png")
plt.show()
print("Chart 3 done!")
#chart4 - Gender VS Stress level
plt.figure(figsize=(8,5))
sns.scatterplot(x="gender",y="stress_level",data=df)
plt.title("Do Stress Level Differ Gender?")
plt.xlabel("Gender")
plt.ylabel("Stress Level")
plt.savefig("Chart4 gender_stress.png")
plt.show()
print("Chart 4 done!")
# Chart 5 - Correlation Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Between All Factors")
plt.savefig("chart5_heatmap.png")
plt.show()
print("Chart 5 done!")
# Step 4 - Machine Learning Model
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Features and Target
X = df[["stress_level", "anxiety_level", "sleep_hours", 
        "addiction_level", "daily_social_media_hours", 
        "academic_performance"]]
y = df["depression_label"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("ML Model done!")