from deepface import DeepFace

# --- CONFIGURATION ---
# IMPORTANT: Replace 'C:/path/to/your/db' with the ABSOLUTE path to your 'db' folder.
# The path must be accessible to DeepFace for it to build the face embeddings.
DATABASE_PATH = "./known_faces"  

# ----------------------------------------------------------------------
# DeepFace.stream() Function
# ----------------------------------------------------------------------

# This single line of code handles:
# 1. Accessing the webcam (cv2.VideoCapture).
# 2. Detecting faces in real-time.
# 3. Comparing detected faces to the known faces in the 'db' folder.
# 4. Drawing the bounding box and the recognized name/identity label.

print("Starting DeepFace real-time stream...")
print(f"Database path: {DATABASE_PATH}")
print("Press 'q' or 'esc' to exit the stream window.")

try:
    DeepFace.stream(
        db_path=DATABASE_PATH,
        # The model to use for face recognition (e.g., VGG-Face, FaceNet, ArcFace, etc.)
        model_name="VGG-Face", 
        # Detector backend (e.g., 'opencv', 'ssd', 'retinaface', 'mtcnn', 'mediapipe'). 
        # 'opencv' is fast, 'retinaface' or 'mtcnn' are more accurate.
        detector_backend="opencv"
    )

except ValueError as e:
    print("\n--- ERROR ---")
    if "The database path you passed does not exist" in str(e):
        print("Database Path Error: Please ensure you set the correct and **absolute** path for 'DATABASE_PATH' in the script.")
    else:
        print(f"An error occurred: {e}")
        
except Exception as e:
    print(f"An unexpected error occurred: {e}")