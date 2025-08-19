import streamlit as st
import os
import shutil
import face_recognition
import cv2
from tempfile import NamedTemporaryFile

# -----------------------------
# Setup
# -----------------------------
DATASET_DIR = "datasets"
os.makedirs(DATASET_DIR, exist_ok=True)

haar_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# In-memory cache of encodings
face_cache = {}


def encode_faces_from_image(image_path: str):
    """Encode faces using dlib, fallback to Haar cascade"""
    img = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(img)

    if not encodings:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        faces = haar_cascade.detectMultiScale(gray, 1.1, 4)

        for (x, y, w, h) in faces:
            face_img = img[y:y + h, x:x + w]
            enc = face_recognition.face_encodings(face_img)
            if enc:
                encodings.append(enc[0])

    return encodings


def load_and_encode_faces(user_id: str):
    """Load dataset for a single user"""
    user_folder = os.path.join(DATASET_DIR, user_id)
    if not os.path.exists(user_folder):
        face_cache[user_id] = {"encodings": [], "names": []}
        return

    encodings, names = [], []
    for filename in os.listdir(user_folder):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            path = os.path.join(user_folder, filename)
            faces = encode_faces_from_image(path)
            for face_enc in faces:
                encodings.append(face_enc)
                names.append(f"{user_id}/{os.path.splitext(filename)[0]}")

    face_cache[user_id] = {"encodings": encodings, "names": names}


def refresh_all_faces():
    """Reload all users into memory"""
    face_cache.clear()
    for user in os.listdir(DATASET_DIR):
        user_folder = os.path.join(DATASET_DIR, user)
        if os.path.isdir(user_folder):
            load_and_encode_faces(user)


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Face Recognition App", layout="wide")
st.title(" Face Recognition System with Custom Dataset")

menu = st.sidebar.radio("Navigation", ["Add Face", "Match Face", "Manage Users", "Dataset Overview"])

if menu == "Add Face":
    st.subheader("Add a New Face to Dataset")
    user_id = st.text_input("Enter User ID")
    uploaded_file = st.file_uploader("Upload Face Image", type=["jpg", "jpeg", "png"])

    if uploaded_file and user_id:
        user_folder = os.path.join(DATASET_DIR, user_id)
        os.makedirs(user_folder, exist_ok=True)
        save_path = os.path.join(user_folder, uploaded_file.name)

        if os.path.exists(save_path):
            st.warning(f" File '{uploaded_file.name}' already exists.")
        else:
            with open(save_path, "wb") as f:
                f.write(uploaded_file.read())
            load_and_encode_faces(user_id)
            st.success(f" Face added for '{user_id}'")

elif menu == "Match Face":
    st.subheader("Match Uploaded Face")
    uploaded_file = st.file_uploader("Upload Face to Match", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        suffix = os.path.splitext(uploaded_file.name)[1]
        with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.read())
            temp_path = tmp.name

        refresh_all_faces()

        all_encodings, all_names = [], []
        for user_data in face_cache.values():
            all_encodings.extend(user_data["encodings"])
            all_names.extend(user_data["names"])

        if not all_encodings:
            st.error(" No known faces available. Please add some first.")
        else:
            test_encodings = encode_faces_from_image(temp_path)
            found_names = []

            for test_encoding in test_encodings:
                matches = face_recognition.compare_faces(all_encodings, test_encoding, tolerance=0.5)
                for i, match in enumerate(matches):
                    if match:
                        found_names.append(all_names[i])

            if found_names:
                st.success(f"Matched with: {', '.join(set(found_names))}")
            else:
                st.error(" No match found.")

        os.remove(temp_path)

elif menu == "Manage Users":
    st.subheader("Delete User Data")
    users = [u for u in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, u))]
    if users:
        user_to_delete = st.selectbox("Select User to Delete", users)
        if st.button("Delete User"):
            shutil.rmtree(os.path.join(DATASET_DIR, user_to_delete))
            face_cache.pop(user_to_delete, None)
            st.success(f" Deleted user '{user_to_delete}'")
    else:
        st.info("No users available.")

elif menu == "Dataset Overview":
    st.subheader(" Dataset Overview")
    users = [u for u in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, u))]
    if not users:
        st.info("No dataset available.")
    else:
        for user in users:
            images = os.listdir(os.path.join(DATASET_DIR, user))
            st.write(f"**{user}** → {len(images)} images")
