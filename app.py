import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from ensemble_boxes import weighted_boxes_fusion
import io

# ==========================================
# 1. Page Configuration & Styling
# ==========================================
st.set_page_config(page_title="Cell Detection System", layout="centered")

st.markdown("""
    <style>
    .big-font {
        font-size:50px !important;
        font-weight: bold;
        color: #008000;
        text-align: center;
        border: 2px solid #008000;
        padding: 10px;
        border-radius: 10px;
        background-color: #f0fff0;
    }
    .result-label {
        font-size: 20px;
        text-align: center;
        color: #555;
    }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# 2. Authentication & Session Memory Setup
# ==========================================
def login():
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False
    
    # Initialize User History in Session State
    if "user_history" not in st.session_state:
        st.session_state["user_history"] = []
    
    # Initialize Latest Run memory to prevent Reset on Download
    if "latest_run" not in st.session_state:
        st.session_state["latest_run"] = None

    if not st.session_state["authenticated"]:
        st.title("🔒 Private Cell Analysis Platform")
        
        with st.form("login_form"):
            user = st.text_input("Username")
            pwd = st.text_input("Password", type="password")
            submit = st.form_submit_button("Login")
            
            if submit:
                if "passwords" in st.secrets and user in st.secrets["passwords"] and st.secrets["passwords"][user] == pwd:
                    st.session_state["authenticated"] = True
                    st.session_state["user"] = user
                    st.rerun()
                else:
                    st.error("❌ Invalid credentials")
        return False
    return True

# ==========================================
# 3. Main Application Logic
# ==========================================
if login():
    st.sidebar.success(f"👤 Logged in as: {st.session_state['user']}")
    if st.sidebar.button("🚪 Logout"):
        st.session_state.clear() # Clear memory on logout for security
        st.rerun()

    st.title("🔬 Advanced Cell Counting System")

    @st.cache_resource
    def load_models():
        m8 = YOLO('yolov8_best.pt')
        m11 = YOLO('yolo11_best.pt')
        m26 = YOLO('yolo26_best.pt')
        return m8, m11, m26
    
    try:
        model8, model11, model26 = load_models()
    except Exception:
        st.error("Models not found. Check repository files.")
        st.stop()

    # Create Tabs for UI Organization
    tab1, tab2 = st.tabs(["🚀 New Analysis", "📂 My Analysis History"])

    # ---------------------------------------------------------
    # TAB 1: NEW ANALYSIS
    # ---------------------------------------------------------
    with tab1:
        st.write("Upload an image to perform Triple WBF Ensemble detection.")
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"], key="uploader")
        conf_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 0.9, 0.25)

        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            img_array = np.array(image)
            if img_array.shape[2] == 4:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
            
            h, w, _ = img_array.shape
            st.image(image, caption="Original Image", use_container_width=True)

            if st.button("🚀 Run Triple WBF Analysis", type="primary", use_container_width=True):
                with st.spinner("Analyzing with 3 models..."):
                    boxes_list, scores_list, labels_list = [], [], []
                    
                    res8 = model8(img_array, conf=conf_threshold, verbose=False)[0]
                    res11 = model11(img_array, conf=conf_threshold, verbose=False)[0]
                    res26 = model26(img_array, conf=conf_threshold, verbose=False)[0]
                    
                    counts = [len(r.boxes) if r.boxes is not None else 0 for r in [res8, res11, res26]]

                    for res in [res8, res11, res26]:
                        curr_boxes, curr_scores, curr_labels = [], [], []
                        if res.boxes is not None:
                            for box, conf, cls in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy()):
                                curr_boxes.append([box[0]/w, box[1]/h, box[2]/w, box[3]/h])
                                curr_scores.append(conf)
                                curr_labels.append(int(cls))
                        boxes_list.append(curr_boxes)
                        scores_list.append(curr_scores)
                        labels_list.append(curr_labels)
                    
                    if any(len(b) > 0 for b in boxes_list): 
                        fused_boxes, fused_scores, _ = weighted_boxes_fusion(
                            boxes_list, scores_list, labels_list, weights=[1, 1, 1], iou_thr=0.5
                        )
                        final_count = len(fused_boxes)
                    else:
                        fused_boxes, final_count = [], 0
                    
                    img_result = img_array.copy()
                    for box in fused_boxes:
                        x1, y1, x2, y2 = int(box[0]*w), int(box[1]*h), int(box[2]*w), int(box[3]*h)
                        cv2.rectangle(img_result, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Store results in Session Memory (prevents reset on download)
                    st.session_state["latest_run"] = {
                        "img_result": img_result,
                        "final_count": final_count,
                        "counts": counts,
                        "filename": uploaded_file.name
                    }

                    # Add to History List
                    st.session_state["user_history"].append(st.session_state["latest_run"])

        # Display the result from MEMORY (not from the button click)
        if st.session_state["latest_run"] is not None:
            run_data = st.session_state["latest_run"]
            st.markdown('<hr>', unsafe_allow_html=True)
            st.markdown('<p class="result-label">Final Ensemble Result (WBF)</p>', unsafe_allow_html=True)
            st.markdown(f'<p class="big-font">{run_data["final_count"]} Cells</p>', unsafe_allow_html=True)
            
            c1, c2, c3 = st.columns(3)
            c1.metric("YOLOv8 Individual", run_data["counts"][0])
            c2.metric("YOLO11 Individual", run_data["counts"][1])
            c3.metric("YOLO26 Individual", run_data["counts"][2])
            
            st.image(run_data["img_result"], caption=f"Analyzed: {run_data['filename']}", use_container_width=True)

            # Convert for Download
            res_img_pil = Image.fromarray(run_data["img_result"])
            buf = io.BytesIO()
            res_img_pil.save(buf, format="PNG")
            byte_im = buf.getvalue()

            st.download_button(
                label="📥 Download Processed Image",
                data=byte_im,
                file_name=f"wbf_result_{run_data['filename']}",
                mime="image/png",
                use_container_width=True
            )

    # ---------------------------------------------------------
    # TAB 2: HISTORY
    # ---------------------------------------------------------
    with tab2:
        st.header("📂 Your Session History")
        st.write("Images processed during this session are saved here.")
        
        if len(st.session_state["user_history"]) == 0:
            st.info("No images analyzed yet. Go to 'New Analysis' to start.")
        else:
            for idx, item in enumerate(reversed(st.session_state["user_history"])):
                with st.expander(f"Image {len(st.session_state['user_history']) - idx}: {item['filename']} ({item['final_count']} Cells)"):
                    st.image(item["img_result"], use_container_width=True)
                    st.write(f"**YOLOv8:** {item['counts'][0]} | **YOLO11:** {item['counts'][1]} | **YOLO26:** {item['counts'][2]}")
