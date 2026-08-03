import cv2
import face_recognition
import os
import pickle

DB_FILE = "face_database.pkl"

def load_database():
    """Loads registered faces from a local file."""
    if os.path.exists(DB_FILE):
        with open(DB_FILE, "rb") as f:
            return pickle.load(f)
    return {}

def save_database(db):
    """Saves registered faces to a local file."""
    with open(DB_FILE, "wb") as f:
        pickle.dump(db, f)

def register_employee(name, image_path):
    """Extracts embeddings and saves them to the local database."""
    db = load_database()
    image = face_recognition.load_image_file(image_path)
    
    # Using 'hog' model because it is highly optimized for older CPUs
    encodings = face_recognition.face_encodings(image, model="hog")
    
    if len(encodings) > 0:
        db[name] = encodings[0]
        save_database(db)
        print(f"Successfully registered: {name}")
        return True
    print("No face detected in the image.")
    return False

def recognize_face(frame):
    """Matches a live camera frame against the local database."""
    db = load_database()
    if not db:
        return "Database Empty"

    # Resize frame to 1/4 size for a massive CPU speed boost
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Detect and encode faces using the fast HOG model
    face_locations = face_recognition.face_locations(rgb_small_frame, model="hog")
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    known_encodings = list(db.values())
    known_names = list(db.keys())

    for face_encoding in face_encodings:
        # Compare face with database (tolerance 0.6 is standard)
        matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.6)
        name = "Unknown"

        if True in matches:
            first_match_index = matches.index(True)
            name = known_names[first_match_index]
            return name
            
    return "No Match"
