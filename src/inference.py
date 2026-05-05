import pickle
import cv2
import mediapipe as mp
import numpy as np

# --- CONFIGURATION ---
MODEL_PATH = './model/model.p'
cap = cv2.VideoCapture(0)

# Dictionary to map class indices (folder names) to Display Text
# WARNING: Update this if you have different classes!
labels_dict = {
    # Letters (A-Z) -> Folder ID: 0-25
    '0': 'A', '1': 'B', '2': 'C', '3': 'D', '4': 'E', '5': 'F',
    '6': 'G', '7': 'H', '8': 'I', '9': 'J', '10': 'K', '11': 'L',
    '12': 'M', '13': 'N', '14': 'O', '15': 'P', '16': 'Q', '17': 'R',
    '18': 'S', '19': 'T', '20': 'U', '21': 'V', '22': 'W', '23': 'X',
    '24': 'Y', '25': 'Z',
    
    # Numbers (0-9) -> Folder ID: 26-35
    '26': '0', '27': '1', '28': '2', '29': '3', '30': '4', '31': '5',
    '32': '6', '33': '7', '34': '8', '35': '9'
}
# --- LOAD MODEL ---
model_dict = pickle.load(open(MODEL_PATH, 'rb'))
model = model_dict['model']

# --- MEDIAPIPE SETUP ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.5)

print("Starting inference... Press 'Q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    H, W, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    
    if results.multi_hand_landmarks:
        # Draw skeleton on hand
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )

        for hand_landmarks in results.multi_hand_landmarks:
            data_aux = []
            x_ = []
            y_ = []
            z_ = []

            # Extract coordinates
            for i in range(len(hand_landmarks.landmark)):
                x = hand_landmarks.landmark[i].x
                y = hand_landmarks.landmark[i].y
                z = hand_landmarks.landmark[i].z
                x_.append(x)
                y_.append(y)
                z_.append(z)

            # --- NORMALIZATION ---
            z_min = min(z_)
            for i in range(len(hand_landmarks.landmark)):
                x = hand_landmarks.landmark[i].x
                y = hand_landmarks.landmark[i].y
                z = hand_landmarks.landmark[i].z
                data_aux.append(x - min(x_))
                data_aux.append(y - min(y_))
                data_aux.append(z - z_min)

            # --- PREDICTION ---
            # Make a prediction using the trained model
            prediction = model.predict([np.asarray(data_aux)])
            
            # Get the predicted label (e.g., '0', '1', '2')
            predicted_label = prediction[0]
            
            # Convert label to display text using the dictionary
            predicted_character = labels_dict.get(predicted_label, "Unknown")

            # --- VISUALIZATION ---
            # Draw bounding box and text
            x1 = int(min(x_) * W) - 10
            y1 = int(min(y_) * H) - 10
            x2 = int(max(x_) * W) - 10
            y2 = int(max(y_) * H) - 10

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
            cv2.putText(frame, predicted_character, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3,
                        cv2.LINE_AA)
            cv2.putText(frame, predicted_character, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 2,
                        cv2.LINE_AA)

    cv2.imshow('Sign Language Detector', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()