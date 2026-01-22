import streamlit as st
import pickle
import pandas as pd

# ============================
# Load pipeline
# ============================
with open("pipe_new.pkl", "rb") as f:
    pipeline = pickle.load(f)

# Get expected feature names
FEATURES = list(pipeline.feature_names_in_)

# ============================
# App UI
# ============================
st.set_page_config(page_title="Traffic Accident Severity Prediction", layout="wide")

st.title("🚗 Traffic Accident Severity Prediction")
st.write(
    "This application predicts traffic accident severity using a trained ML pipeline."
)
st.image(
    "pipe img.png",
    caption="Traffic Accident Severity Prediction",
    width=600,
    use_container_width=True
)

# ============================
# Sidebar Inputs (USER-FACING)
# ============================
st.sidebar.header("Accident Details")

educational_level = st.sidebar.selectbox(
    "Educational Level",
    ["Illiterate", "Primary school", "Junior high school",
     "High school", "Above high school"]
)

vehicle_driver_relation = st.sidebar.selectbox(
    "Vehicle–Driver Relation",
    ["Employee", "Owner", "Unknown"]
)

driving_experience = st.sidebar.selectbox(
    "Driving Experience",
    ["Below 1yr", "1-2yr", "2-5yr", "5-10yr", "Above 10yr"]
)

type_of_vehicle = st.sidebar.selectbox(
    "Type of Vehicle",
    ["Automobile", "Public transport", "Truck", "Motorcycle", "Other"]
)

road_surface_type = st.sidebar.selectbox(
    "Road Surface Type",
    ["Asphalt roads", "Gravel roads", "Earth roads"]
)

light_conditions = st.sidebar.selectbox(
    "Light Conditions",
    ["Daylight", "Darkness", "Darkness with lights"]
)

speed_limit = st.sidebar.slider("Speed Limit (km/h)", 20, 120, 60)

number_of_vehicles = st.sidebar.slider(
    "Number of Vehicles Involved", 1, 5, 1
)

# ============================
# Build FULL input row
# ============================
input_dict = {col: "Unknown" for col in FEATURES}

# Map user inputs
input_dict.update({
    "Educational_level": educational_level,
    "Vehicle_driver_relation": vehicle_driver_relation,
    "Driving_experience": driving_experience,
    "Type_of_vehicle": type_of_vehicle,
    "Road_surface_type": road_surface_type,
    "Light_conditions": light_conditions,
    "Speed_limit": speed_limit,
    "Number_of_vehicles_involved": number_of_vehicles
})

input_df = pd.DataFrame([input_dict], columns=FEATURES)

# ============================
# Prediction
# ============================
if st.button("Predict Severity"):
    try:
        prediction = pipeline.predict(input_df)[0]

        severity_map = {
            0: "🟢 Minor Injury",
            1: "🟠 Serious Injury",
            2: "🔴 Fatal Injury"
        }

        st.success(f"### Predicted Accident Severity: {severity_map[prediction]}")

    except Exception as e:
        st.error("❌ Prediction failed. Training schema mismatch.")
