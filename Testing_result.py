import cv2
import numpy as np
from google.colab.patches import cv2_imshow
import mediapipe as mp
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder

#Load Model
model = load_model("/content/sign_alphabet_model.h5")

#LABEL ENCODER
labels = ['A','B','C','D','E','F','G','H','I','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y']  # <-- PUT YOUR LABEL LIST HERE
le = LabelEncoder()
le.fit(labels)

#MEDIAPIPE SETUP
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def extract_keypoints(img_path):
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    with mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5) as hands:
        results = hands.process(img_rgb)
        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0]
            keypoints = []
            for lm in landmarks.landmark:
                keypoints.extend([lm.x, lm.y, lm.z])
            return keypoints, results.multi_hand_landmarks
        else:
            return None, None

#INPUT IMAGE
img_path = "/content/WhatsApp Image 2025-11-14 at 14.49.33.jpeg"  
img = cv2.imread(img_path)
keypoints, hand_landmarks = extract_keypoints(img_path)

display_img = img.copy()

if hand_landmarks:
    for landmarks in hand_landmarks:
        mp_drawing.draw_landmarks(
            display_img,
            landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=3),
            mp_drawing.DrawingSpec(color=(0,0,255), thickness=2)
        )

if keypoints is not None:
    pred = model.predict(np.array([keypoints]))
    class_id = np.argmax(pred)
    confidence = pred[0][class_id]
    predicted_label = le.inverse_transform([class_id])[0]

    cv2.putText(display_img, f"{predicted_label} ({confidence:.2f})", (10,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    print("-------------------------------------")
    print("Predicted Sign:", predicted_label)
    print("Confidence:", round(confidence, 2))
    print("-------------------------------------")

else:
    print("Hand not detected in the image.")

cv2_imshow(display_img)
