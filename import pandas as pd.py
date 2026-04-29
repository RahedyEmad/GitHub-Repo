import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN
from sklearn.metrics import classification_report



# =====================
# 1. Load Data
# =====================
df = pd.read_csv(r"D:\data_mining\final_data.csv")

# =====================
# 2. Features
# =====================
x = df.drop("stroke", axis=1)
y = df["stroke"]

# =====================
# 3. Split
# =====================
x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42,
    stratify=y  
)

# =====================
# 4. Columns to scale
# =====================
num_cols = ["age", "bmi", "avg_glucose_level"]

# =====================
# 5. Preprocessor
# =====================
preprocessor = ColumnTransformer(
    transformers=[
        ("num", MinMaxScaler(), num_cols)
    ],
    remainder="passthrough"
)

# =====================
# 6. Preprocess
# =====================
x_train_processed = preprocessor.fit_transform(x_train)
x_test_processed = preprocessor.transform(x_test)

# =====================
# 7. Handle imbalance (SMOTE)
# =====================
smote = SMOTE(random_state=42)
smote_enn = SMOTEENN(random_state=42)
x_train_res, y_train_res = smote_enn.fit_resample(x_train_processed, y_train)
# =====================
## =====================
# 8. Model
# =====================
model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=(len(y_train[y_train==0]) / len(y_train[y_train==1])),
    eval_metric="logloss",
    random_state=42
)

model.fit(x_train_res, y_train_res)

# =====================
# 9. Feature Importance
# =====================
features = preprocessor.get_feature_names_out()
importance = model.feature_importances_

df_imp = pd.DataFrame({
    "feature": features,
    "importance": importance
}).sort_values(by="importance", ascending=False)

print("\nTop Features:")
print(df_imp.head(10))

# =====================
# 10. Prediction (Test)
# =====================
proba = model.predict_proba(x_test_processed)

y_pred = (proba[:,1] > 0.25).astype(int)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# =====================
# 11. Accuracy
# =====================
print("Accuracy:", accuracy_score(y_test, y_pred))
# =====================
# 9. Evaluation
# =====================
y_pred = model.predict(x_test_processed)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nTarget Distribution:\n", y.value_counts())

# =====================
# 10. Save
# =====================
joblib.dump(model, "model.pkl")
joblib.dump(preprocessor, "preprocessor.pkl")

# =====================
# 11. Load (للـ deployment)
# =====================
model = joblib.load("model.pkl")
preprocessor = joblib.load("preprocessor.pkl")

# =====================
# 12. USER INPUT
# =====================
x=input("Do you want to enter new data for prediction? (yes/no): ").lower()
while x == "yes": 
    
    
    print("\n====== ENTER DATA ======\n")

    age = float(input("Age: "))
    hypertension = int(input("Hypertension (0/1): "))
    heart_disease = int(input("Heart disease (0/1): "))
    avg_glucose_level = float(input("Glucose level: "))
    bmi = float(input("BMI: "))

    gender = input("Gender (Male/Female/Other): ")
    ever_married = input("Ever married (Yes/No): ")
    work_type = input("Work type (Private/Self-employed/Never_worked/children): ")
    residence = input("Residence (Urban/Rural): ")
    smoking = input("Smoking (never smoked/smokes/formerly smoked): ")
    age_group = input("Age group (Young/Old/Very Old): ")

# =====================
# 13. Build input (نفس التدريب)
# =====================
    user_data = pd.DataFrame([{
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "avg_glucose_level": avg_glucose_level,
        "bmi": bmi,

        "gender_Male": 1 if gender == "Male" else 0,
        "gender_Other": 1 if gender == "Other" else 0,

        "ever_married_Yes": 1 if ever_married == "Yes" else 0,

        "work_type_Never_worked": 1 if work_type == "Never_worked" else 0,
        "work_type_Private": 1 if work_type == "Private" else 0,
        "work_type_Self-employed": 1 if work_type == "Self-employed" else 0,
        "work_type_children": 1 if work_type == "children" else 0,

        "Residence_type_Urban": 1 if residence == "Urban" else 0,

        "smoking_status_never smoked": 1 if smoking == "never smoked" else 0,
        "smoking_status_smokes": 1 if smoking == "smokes" else 0,

        "age_group_Old": 1 if age_group == "Old" else 0,
        "age_group_Very Old": 1 if age_group == "Very Old" else 0,
        "age_group_Young": 1 if age_group == "Young" else 0,
    }])

    print("\n=== RAW INPUT ===")
    print(user_data)

# =====================
# 14. Preprocess input
# =====================
    processed_data = preprocessor.transform(user_data)

    print("\n=== AFTER PREPROCESSING ===")
    print(processed_data)

# =====================
# 15. Prediction
# ====================
    prediction = model.predict(processed_data)
    proba = model.predict_proba(processed_data)

    print("\n====================")
    print("Prediction (0 = No Stroke, 1 = Stroke):", prediction[0])
    print("Stroke Probability:", round(proba[0][1], 3))
    print("====================")
    x = input("\nDo you want to enter new data again? (yes/no): ").lower()
    

