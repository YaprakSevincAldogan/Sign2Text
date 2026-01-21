import os
import pickle
import cv2
import mediapipe as mp
import numpy as np

# --- CONFIGURATION ---
DATA_DIR = './data'
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

number_of_classes = 3  # Example: 'A', 'B', 'C'
dataset_size = 100     # Number of samples per class

# --- MEDIAPIPE SETUP ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

# --- DATA COLLECTION ---
cap = cv2.VideoCapture(0)

data = []
labels = []

for j in range(number_of_classes):
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        break

    print(f'Collecting data for class index {j}. Press "Q" to start!')

    # Wait for user input to start collection
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        cv2.putText(frame, 'If you are ready please press "Q" to start collecting!', (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow('Frame', frame)
        if cv2.waitKey(25) == ord('q'):
            break

    counter = 0
    while counter < dataset_size:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                
                mp_drawing.draw_landmarks(
                    frame, 
                    hand_landmarks, 
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )

                # Extract x, y coordinates
                data_aux = []
                x_ = []
                y_ = []

                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    x_.append(x)
                    y_.append(y)

                # Normalize coordinates (center the hand)
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    data_aux.append(x - min(x_))
                    data_aux.append(y - min(y_))

                data.append(data_aux)
                labels.append(j) # Class index (0, 1, 2...)
                counter += 1
                print(f"Collected sample {counter}/{dataset_size} for class {j}")

cap.release()
cv2.destroyAllWindows()

# --- SAVE DATA ---
f = open(os.path.join(DATA_DIR, 'data.pickle'), 'wb')
pickle.dump({'data': data, 'labels': labels}, f)
f.close()
print("Data collection completed and saved!")