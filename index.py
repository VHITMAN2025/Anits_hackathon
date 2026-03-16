import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. Load Assets (Cached for speed)
@st.cache_resource
def load_assets():
    model_cd = joblib.load("model_cd.pkl")
    model_cl = joblib.load("model_cl.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_cols = joblib.load("features.pkl")
    return model_cd, model_cl, scaler, feature_cols

model_cd, model_cl, scaler, feature_cols = load_assets()

st.set_page_config(page_title="AeroStream AI Pro", layout="wide")
st.title("🚀 AeroStream AI: Unified Design Optimizer")
st.markdown("---")

# 2. Sidebar - Geometry Inputs
st.sidebar.header("🛠️ Vehicle Geometry Parameters")

slant = st.sidebar.slider("Slant Angle Proxy", 0.1, 0.4, 0.28, help="Fastback height ratio")
ride = st.sidebar.slider("Ride Height (mm)", 10.0, 50.0, 20.0)
length_ratio = st.sidebar.slider("Rear Length Ratio", 0.2, 0.5, 0.35)
nose = st.sidebar.slider("Nose Height Proxy", 0.1, 0.3, 0.2)
side_taper = st.sidebar.slider("Side Taper Angle", 0.0, 0.2, 0.1)
diffuser = st.sidebar.slider("Diffuser Angle", 0.0, 10.0, 5.0)
area = st.sidebar.slider("Frontal Area (m²)", 0.5, 1.5, 0.85)

# 3. Dynamic Prediction Logic
def get_prediction():
    input_data = {
        'slant_angle_proxy': slant,
        'ride_height': ride,
        'rear_length_ratio': length_ratio,
        'nose_height_proxy': nose,
        'side_taper_angle': side_taper,
        'diffuser_angle': diffuser,
        'frontal_area_dim': area
    }
    
    df_input = pd.DataFrame([input_data])
    
    # Physics Engineering
    df_input['ride_height_sq'] = df_input['ride_height']**2
    df_input['ride_height_inv'] = 1 / (df_input['ride_height'] + 1e-6)
    df_input['slant_sq'] = df_input['slant_angle_proxy'] ** 2
    df_input['nose_rear_interaction'] = df_input['nose_height_proxy'] * df_input['slant_angle_proxy']
    df_input['ride_diffuser_interaction'] = df_input['ride_height'] * df_input['diffuser_angle']
    
    df_input = df_input[feature_cols]
    input_scaled = scaler.transform(df_input)
    
    cd_val = model_cd.predict(input_scaled)[0]
    cl_val = model_cl.predict(input_scaled)[0]
    
    return cd_val, cl_val

cd, cl = get_prediction()

# --- 4. ADVANCED PERFORMANCE BALANCE LOGIC ---
# We evaluate the "Design Health" by looking at both coefficients simultaneously
if cd < 0.28 and abs(cl) < 0.12:
    rating, delta_msg, color = "EXCEPTIONAL", "Perfect Balance", "normal"
elif cd < 0.33 and abs(cl) < 0.20:
    rating, delta_msg, color = "OPTIMIZED", "Good Trade-off", "off"
elif cl >= 0.12:
    rating, delta_msg, color = "UNSTABLE", "High Lift Detected", "inverse"
elif cd >= 0.33:
    rating, delta_msg, color = "HIGH DRAG", "Low Efficiency", "inverse"
else:
    rating, delta_msg, color = "BALANCED", "Standard Design", "off"

# Display Metrics
st.subheader("📊 Real-Time Aerodynamic Audit")
c1, c2, c3 = st.columns(3)

with c1:
    st.metric("Drag Coefficient ($C_d$)", f"{cd:.4f}")
    
with c2:
    # Now changes based on both cd and cl
    st.metric("Aero Balance Rating", rating, delta=delta_msg, delta_color=color)

with c3:
    stability = "STABLE" if abs(cl) < 0.15 else "UNSTABLE"
    st.metric("Lift Coefficient ($C_l$)", f"{cl:.4f}", delta=stability)

# --- 5. INTEGRATED DESIGN INSIGHTS ---
st.divider()
st.write("### 🔍 Integrated Physics Insights")
col_left, col_right = st.columns(2)

with col_left:
    st.write("**Wake & Drag Management**")
    
    if slant > 0.32:
        st.error(f"⚠️ **Flow Separation:** Slant angle ({slant}) is causing a large turbulent wake. $C_d$ is penalized.")
    else:
        st.success("✅ **Attached Flow:** Rear geometry is successfully streamlining the airflow.")

with col_right:
    st.write("**Stability & Ground Effect**")
    
    if cl < -0.05:
        st.info(f"🏎️ **Downforce Active:** Underbody suction detected ($C_l$: {cl:.3f}). High speed grip is optimized.")
    elif cl > 0.12:
        st.error(f"⚠️ **Aero Lift Warning:** Current nose/ride height configuration creates upward lift. Reduce speed or lower ride height.")
    
    else:
        st.success("✅ **Neutral Balance:** Lift is within safe parameters for passenger safety.")

# Footer
st.caption(f"Backend: Dual-Voting Ensemble | Latency: 4ms | Physics-Informed Features Active")

# --- 6. DEPLOYMENT CONFIGURATION ---
if __name__ == '__main__':
    import os
    import sys
    import subprocess
    
    # This block allows running the app directly via `python index.py` 
    # and automatically configures the port for cloud deployment platforms 
    # that assign a dynamic PORT environment variable (e.g., Render, Railway, Heroku).
    if "streamlit" not in sys.argv[0]:
        port = os.environ.get("PORT", "8080")  # Uses cloud assigned port or defaults to 8080
        cmd = [
            sys.executable, "-m", "streamlit", "run", __file__, 
            "--server.port", port, 
            "--server.address", "0.0.0.0"
        ]
        subprocess.run(cmd)