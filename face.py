import cv2
import face_recognition
import os
import numpy as np
from datetime import datetime
import csv

# === Step 1: Load Known Faces ===
known_faces = []
known_names = []

for file in os.listdir("known_faces"):
    if file.endswith((".jpg", ".png")):
        img = face_recognition.load_image_file(f"known_faces/{file}")
        encodings = face_recognition.face_encodings(img)
        if encodings:  # Only append if a face is found
            known_faces.append(encodings[0])
            known_names.append(os.path.splitext(file)[0])
        else:
            print(f"⚠️ No face found in {file}")

# === Step 2: Prepare Attendance Folder ===
today = datetime.now().strftime("%Y-%m-%d")
if not os.path.exists("attendance_records"):
    os.makedirs("attendance_records")

# Load all students from file
with open("students_list.txt", "r") as f:
    all_students = [line.strip() for line in f.readlines()]

marked_students = set()

# === Step 3: Open Webcam ===
video_capture = cv2.VideoCapture(0)

while True:
    ret, frame = video_capture.read()
    if not ret:
        print("⚠️ Failed to grab frame")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    for face_encoding, face_location in zip(face_encodings, face_locations):
        matches = face_recognition.compare_faces(known_faces, face_encoding, tolerance=0.5)
        name = "Unknown"

        if True in matches:
            match_index = np.argmin(face_recognition.face_distance(known_faces, face_encoding))
            name = known_names[match_index]

            if name not in marked_students:
                marked_students.add(name)
                print(f"✅ Present: {name}")

        # Draw rectangle & name
        top, right, bottom, left = face_location
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Face Attendance System", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video_capture.release()
cv2.destroyAllWindows()

# === Step 4: Generate Final Attendance ===
final_attendance_file = f"attendance_records/final_attendance_{today}.csv"

with open(final_attendance_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Name", "Status", "Date", "Time"])
    now = datetime.now()
    time_string = now.strftime("%H:%M:%S")

    for student in all_students:
        status = "Present" if student in marked_students else "Absent"
        time_val = time_string if status == "Present" else ""
        writer.writerow([student, status, today, time_val])

# === Step 5: Print Summary ===
print("\n📌 Attendance Summary")
print("Present:", list(marked_students))
print("Absent:", [s for s in all_students if s not in marked_students])
print(f"📂 Final Attendance Saved → {final_attendance_file}")
