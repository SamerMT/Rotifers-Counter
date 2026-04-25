import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from ensemble_boxes import weighted_boxes_fusion

# ==========================================
# 1. Page Configuration
# ==========================================
st.set_page_config(page_title="Cell Detection System", layout="centered")

# ==========================================
# 2. Authentication System (using st.secrets)
# ==========================================
def login():
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False

    if not st.session_state["authenticated"]:
        st.title("🔒 Secure Triple Ensemble Platform")
        st.info("Access restricted. Please log in.")
        
        with st.form("login_form"):
            user = st.text_input("Username")
            pwd = st.text_input("Password", type="password")
            submit = st.form_submit_button("Login")
            
            if submit:
                # Check credentials against Streamlit secrets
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
    st.sidebar.success(f"👤 Welcome, {st.session_state['user']}")
    if st.sidebar.button("🚪 Logout"):
        st.session_state["authenticated"] = False
        st.rerun()

    st.title("🔬 Triple WBF Ensemble System")

    # Load models from the local repository directory
    @st.cache_resource
    def load_models():
        m8 = YOLO('yolov8_best.pt')
        m11 = YOLO('yolo11_best.pt')
        m26 = YOLO('yolo26_best.pt')
        return m8, m11, m26
    
    with st.spinner("Loading AI models..."):
        try:
            model8, model11, model26 = load_models()
        except Exception as e:
            st.error("Error loading models. Ensure .pt files are in the repository.")
            st.stop()

    # File uploader and settings
    uploaded_file = st.file_uploader("Upload an image for analysis", type=["jpg", "png", "jpeg"])
    conf_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 0.9, 0.25)

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        img_array = np.array(image)
        
        # Convert RGBA to RGB if necessary
        if img_array.shape[2] == 4:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
        
        h, w, _ = img_array.shape
        st.image(image, caption="Original Image", use_container_width=True)

        # Trigger analysis
        if st.button("🚀 Analyze & Ensemble", type="primary"):
            with st.spinner("Processing..."):
                boxes_list, scores_list, labels_list = [], [], []
                
                # Perform inference with each model
                res8 = model8(img_array, conf=conf_threshold, verbose=False)[0]
                res11 = model11(img_array, conf=conf_threshold, verbose=False)[0]
                res26 = model26(img_array, conf=conf_threshold, verbose=False)[0]
                
                counts = [len(r.boxes) if r.boxes is not None else 0 for r in [res8, res11, res26]]

                # Prepare predictions for WBF
                for res in [res8, res11, res26]:
                    curr_boxes, curr_scores, curr_labels = [], [], []
                    if res.boxes is not None:
                        for box, conf, cls in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy()):
                            curr_boxes.append([max(0, box[0]/w), max(0, box[1]/h), min(1, box[2]/w), min(1, box[3]/h)])
                            curr_scores.append(conf)
                            curr_labels.append(int(cls))
                    boxes_list.append(curr_boxes)
                    scores_list.append(curr_scores)
                    labels_list.append(curr_labels)
                
                # Apply Weighted Boxes Fusion (WBF)
                if any(len(b) > 0 for b in boxes_list): 
                    fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
                        boxes_list, scores_list, labels_list, weights=[1, 1, 1], iou_thr=0.5, skip_box_thr=0.0001
                    )
                    final_count = len(fused_boxes)
                else:
                    fused_boxes, fused_scores, final_count = [], [], 0
                
                # Draw final boxes on the image
                img_result = img_array.copy()
                for box, score in zip(fused_boxes, fused_scores):
                    x1, y1, x2, y2 = int(box[0]*w), int(box[1]*h), int(box[2]*w), int(box[3]*h)
                    cv2.rectangle(img_result, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(img_result, f'{score:.2f}', (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                
                # Display results
                st.success(f"Final Result (Triple WBF): {final_count} cells detected.")
                
                col1, col2, col3 = st.columns(3)
                col1.metric("YOLOv8", counts[0])
                col2.metric("YOLO11", counts[1])
                col3.metric("YOLO26", counts[2])
                
                st.image(img_result, caption="Detected Cells", use_container_width=True)