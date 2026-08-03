import streamlit as st
import cv2
import face_recognition
import os
import pickle
import numpy as np
import time
import pandas as pd
from datetime import datetime
from PIL import Image

DB_FILE = "face_database.pkl"
LOG_FILE = "attendance_log.csv"

# --- SECURE PASSWORD DEPLOYMENT CHECK ---
try:
    if "ADMIN_PASSWORD" in st.secrets:
        ADMIN_PASSWORD = st.secrets["ADMIN_PASSWORD"]
    else:
        ADMIN_PASSWORD = "admin123" 
except Exception:
    ADMIN_PASSWORD = "admin123" 

# --- HELPER FUNCTIONS ---
def load_database():
    if os.path.exists(DB_FILE):
        with open(DB_FILE, "rb") as f:
            try:
                return pickle.load(f)
            except Exception:
                return {}
    return {}

def save_database(db):
    with open(DB_FILE, "wb") as f:
        pickle.dump(db, f)

def log_attendance(name):
    """Logs check-in time to a permanent CSV file with a 10-minute cooldown."""
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    
    if not os.path.exists(LOG_FILE) or os.path.getsize(LOG_FILE) == 0:
        df = pd.DataFrame(columns=["Name", "Date", "Time", "Timestamp"])
        df.to_csv(LOG_FILE, index=False)
        
    try:
        df = pd.read_csv(LOG_FILE)
    except pd.errors.EmptyDataError:
        df = pd.DataFrame(columns=["Name", "Date", "Time", "Timestamp"])
    
    user_logs = df[df["Name"] == name]
    if not user_logs.empty:
        last_log_time = user_logs["Timestamp"].iloc[-1]
        if (time.time() - last_log_time) < 600:  # 10 minutes
            return False
            
    new_row = pd.DataFrame([{"Name": name, "Date": date_str, "Time": time_str, "Timestamp": time.time()}])
    df = pd.concat([df, new_row], ignore_index=False)
    df.to_csv(LOG_FILE, index=False)
    return True

# --- STREAMLIT UI SETUP ---
st.set_page_config(page_title="Office Face Attendance", layout="centered")

# --- CUSTOM RED SIDEBAR CSS ---
st.markdown(
    """
    <style>
        [data-testid="stSidebar"] { background-color: #D32F2F !important; }
        [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, 
        [data-testid="stSidebar"] h3, [data-testid="stSidebar"] p, 
        [data-testid="stSidebar"] span, [data-testid="stSidebar"] label { color: #FFFFFF !important; }
        [data-testid="stSidebar"] input { color: #000000 !important; }
    </style>
    """, unsafe_allow_html=True
)

# --- SIDEBAR LOGO & DESIGN ---
with st.sidebar:
    if os.path.exists("lock.png"):
        st.image(Image.open("lock.png"), use_container_width=True)
    else:
        st.title("🏢 SmartGate AI")
    st.markdown("---")
    st.subheader("👨‍💻 Lead AI Engineer")
    if os.path.exists("IMG-20260704-WA0633.jpg"):
        st.image(Image.open("IMG-20260704-WA0633.jpg"), caption="Sulayman Bah", use_container_width=True)
    else:
        st.info("Sulayman Bah")
    st.markdown("---")
    st.header("🔐 HR Admin Access")
    password_input = st.sidebar.text_input("Enter Admin Password:", type="password")
    is_admin = password_input == ADMIN_PASSWORD

st.title("🏢 Office Face Recognition System")
st.write("Lightweight commercial-grade MVP.")

# Handle view permissions based on Admin Login credentials
if is_admin:
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📸 Live Attendance Scan", 
        "👤 Register New Employee", 
        "📊 Registered Dashboard", 
        "📈 Check-In Logs", 
        "⚙️ Manage System"
    ])
else:
    tab1, = st.tabs(["📸 Live Attendance Scan"])

# --- TAB 1: LIVE ATTENDANCE SCAN ---
with tab1:
    st.header("Real-Time Check-In")
    st.write("Snap a quick snapshot to verify your identity and check in.")
    
    live_snap = st.camera_input("Scan Face", key="live_scan_cam")
    
    if live_snap:
        db = load_database()
        if not db:
            st.warning("The employee database is currently empty. Please ask an admin to register you.")
        else:
            with st.spinner("Analyzing biometric markers..."):
                file_bytes = np.asarray(bytearray(live_snap.read()), dtype=np.uint8)
                frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                
                yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
                yuv[:,:,0] = cv2.equalizeHist(yuv[:,:,0])
                bright_frame = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
                rgb_frame = cv2.cvtColor(bright_frame, cv2.COLOR_BGR2RGB)
                
                h, w, _ = rgb_frame.shape
                
                live_locations = face_recognition.face_locations(rgb_frame, model="hog")
                if len(live_locations) == 0:
                    live_locations = [(0, w, h, 0)]
                
                live_encodings = face_recognition.face_encodings(rgb_frame, known_face_locations=live_locations)
                
                if len(live_encodings) == 0:
                    st.error("Matrix generation error. Center your face directly in the frame.")
                else:
                    # FIXED: Extract the raw 1D array element directly to match array data shapes
                    live_encoding = live_encodings[0]
                    matched = False
                    
                    for name, data in db.items():
                        # Handle old raw vectors vs new nested metadata dictionary schemas seamlessly
                        stored_val = data["encoding"] if isinstance(data, dict) else data
                        
                        # FIXED: Unpack inner dimensions safely to isolate pure 1D comparison vectors
                        if isinstance(stored_val, list) and len(stored_val) > 0:
                            stored_encoding = stored_val[0]
                        elif isinstance(stored_val, np.ndarray) and len(stored_val.shape) > 1:
                            stored_encoding = stored_val[0]
                        else:
                            stored_encoding = stored_val
                        
                        match = face_recognition.compare_faces([stored_encoding], live_encoding, tolerance=0.65)
                        if match[0]:
                            logged_now = log_attendance(name)
                            if logged_now:
                                st.success(f"✅ Welcome, {name}! Your check-in time has been logged successfully.")
                            else:
                                st.info(f"ℹ️ Hello {name}, your attendance was already recorded within the last 10 minutes.")
                            matched = True
                            break
                    
                    if not matched:
                        st.error("❌ Identity Match Failed. Unknown Face Profile.")

if is_admin:
    # --- TAB 2: REGISTER NEW EMPLOYEE ---
    with tab2:
        st.header("Onboard New Staff")
        emp_name = st.text_input("Enter Employee Full Name:", key="register_name_input")
        cam_image = st.camera_input("Take a registration photo", key="reg_cam_input")
        
        if st.button("Save to Database"):
            if not emp_name.strip() or cam_image is None:
                st.error("Please provide both a name and a snapshot.")
            else:
                with st.spinner("Processing biometric layout..."):
                    file_bytes = np.asarray(bytearray(cam_image.read()), dtype=np.uint8)
                    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                    
                    yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
                    yuv[:,:,0] = cv2.equalizeHist(yuv[:,:,0])
                    bright_image = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
                    rgb_image = cv2.cvtColor(bright_image, cv2.COLOR_BGR2RGB)
                    
                    h, w, _ = rgb_image.shape
                    face_locations = face_recognition.face_locations(rgb_image, model="hog")
                    if len(face_locations) == 0:
                        face_locations = [(0, w, h, 0)]
                        
                    encodings = face_recognition.face_encodings(rgb_image, known_face_locations=face_locations)
                    
                    if len(encodings) > 0:
                        db = load_database()
                        db[emp_name] = {
                            "encoding": encodings,
                            "reg_date": datetime.now().strftime("%Y-%m-%d %H:%M")
                        }
                        save_database(db)
                        st.success(f"🎉 Success! {emp_name} has been registered into the core database.")
                    else:
                        st.error("Matrix generation error. Try taking another snapshot.")

    # --- TAB 3: REGISTERED DASHBOARD ---
    with tab3:
        st.header("👥 Main Employee Registry Dashboard")
        db = load_database()
        
        if db:
            if os.path.exists(LOG_FILE) and os.path.getsize(LOG_FILE) > 0:
                try:
                    total_logs = pd.read_csv(LOG_FILE)
                except Exception:
                    total_logs = pd.DataFrame(columns=["Name"])
            else:
                total_logs = pd.DataFrame(columns=["Name"])
            
            m1, m2 = st.columns(2)
            m1.metric("Total Active Registered Staff", len(db))
            m2.metric("Total Historical Check-Ins", len(total_logs))
            st.markdown("---")
            
            for name, data in db.items():
                reg_date = data["reg_date"] if isinstance(data, dict) and "reg_date" in data else "Legacy Record"
                user_check_ins = len(total_logs[total_logs["Name"] == name]) if not total_logs.empty else 0
                
                with st.container(border=True):
                    c1, c2, c3 = st.columns()
                    c1.markdown("### 👤")
                    c2.markdown(f"**Name:** {name}  \n**Onboarded:** `{reg_date}`")
                    c3.markdown(f"**Check-Ins:** {user_check_ins}")
                    
            else:
                st.info("The dashboard metric interface is empty. Register a user first.")
                # --- TAB 4: CHECK-IN LOGS ---
                with tab4:st.header("📈 Enterprise Check-In Ledger Logs")
                if os.path.exists(LOG_FILE) and os.path.getsize(LOG_FILE) > 0:
                    try:
                        log_df = pd.read_csv(LOG_FILE)
                    except Exception:
                        
                        log_df = pd.DataFrame()
                        if not log_df.empty:
                            st.dataframe(log_df[["Name", "Date", "Time"]].copy().iloc[::-1], use_container_width=True)
                            csv_data = log_df[["Name", "Date", "Time"]].to_csv(index=False).encode('utf-8')
                            st.download_button(label="📥 Download Attendance Report (.CSV)",
                                               data=csv_data,
                                               file_name=f"attendance_report_{datetime.now().strftime('%Y%m%d')}.csv",mime="text/csv")
                        else:
                            st.info("No attendance records logged yet today.")
                            # --- TAB 5: ADMIN PROFILE MANAGER ---
                with tab5:st.header("⚙️ Core File Control System")
                db = load_database()
                if db:
                    st.write("Remove profiles or wipe data from the core system engine repository below:")
                    for name in list(db.keys()):
                        col1, col2 = st.columns()
                        col1.subheader(f"👤 {name}")
                        if col2.button("🗑️ Delete", key=f"del_{name}"):
                            del db[name]
                            save_database(db)
                            st.success(f"Removed {name} successfully!")
                            time.sleep(1)
                            st.rerun()
                else:
                    st.info("The database face file repository is empty.")