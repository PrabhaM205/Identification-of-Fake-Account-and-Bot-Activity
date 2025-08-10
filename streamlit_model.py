import os
import pandas as pd
import joblib
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# 1. Load the Dataset and Define Features
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("preprocessed_kaggle_bot_accounts.csv")
    return df

df = load_data()

# Candidate features used for prediction (12 features)
candidate_features = [
    'GENDER', 'IS_GLOGIN', 'FOLLOWER_COUNT', 'FOLLOWING_COUNT',
    'DATASET_COUNT', 'CODE_COUNT', 'DISCUSSION_COUNT', 'AVG_NB_READ_TIME_MIN',
    'REGISTRATION_LOCATION', 'TOTAL_VOTES_GAVE_NB', 'TOTAL_VOTES_GAVE_DS',
    'TOTAL_VOTES_GAVE_DC'
]

# -----------------------------
# 2. Load or Train the Model and Scaler
# -----------------------------
model_filename = "rf_bot_detector_model.pkl"
scaler_filename = "scaler.pkl"

@st.cache_resource
def load_model():
    if os.path.exists(model_filename):
        rf_clf = joblib.load(model_filename)
        return rf_clf
    else:
        st.error("Trained model not found. Please train the model first.")
        st.stop()

@st.cache_resource
def load_scaler():
    if os.path.exists(scaler_filename):
        scaler = joblib.load(scaler_filename)
        # Check if the scaler was trained on the expected number of features
        if scaler.n_features_in_ != len(candidate_features):
            st.write(f"Loaded scaler expects {scaler.n_features_in_} features; refitting on {len(candidate_features)} features.")
            scaler = StandardScaler()
            scaler.fit(df[candidate_features])
            joblib.dump(scaler, scaler_filename)
        return scaler
    else:
        scaler = StandardScaler()
        scaler.fit(df[candidate_features])
        joblib.dump(scaler, scaler_filename)
        return scaler

rf_clf = load_model()
scaler = load_scaler()

# -----------------------------
# 3. Define the Prediction Function
# -----------------------------
def predict_account(username):
    # Find the row(s) with the given username in the "NAME" column
    user_rows = df[df['NAME'] == username]
    if user_rows.empty:
        return {"error": f"Username '{username}' not found in the dataset."}
    
    # If multiple entries are found, use the first one
    if len(user_rows) > 1:
        st.write("Multiple entries found for the username. Using the first entry.")
    user_row = user_rows.iloc[0]
    
    # Extract candidate features and reshape for a single sample
    user_features = user_row[candidate_features].values.reshape(1, -1)
    
    # Standardize features using the loaded scaler
    user_features_scaled = scaler.transform(user_features)
    
    # Predict using the RandomForest model
    prediction = rf_clf.predict(user_features_scaled)
    
    # Interpret prediction (assuming 1 = Fake Account/Bot, 0 = Real Account)
    result = "Fake Account/Bot" if prediction[0] == 1 else "Real Account"
    return {"username": username, "result": result}

# -----------------------------
# 4. Streamlit App Layout for Real-Time Input
# -----------------------------
st.title("Account Prediction App")
st.write("Enter a username to see if the account is Fake (Bot) or Real.")

username_input = st.text_input("Username:")

if st.button("Predict"):
    if username_input:
        prediction_result = predict_account(username_input)
        if "error" in prediction_result:
            st.error(prediction_result["error"])
        else:
            st.success(f"The account '{prediction_result['username']}' is predicted as: {prediction_result['result']}")
    else:
        st.warning("Please enter a username.")
