import os
import pickle
import mediapipe as mp
import cv2
import matplotlib.pyplot as plt
import numpy as np

# --- CONFIGURATION ---
DATA_DIR = './data/raw_images'
PICKLE_PATH = './data/data.pickle'

# --- MEDIAPIPE SETUP ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Using static_image_mode=True for processing individual images
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

data = []
labels = []

ENABLE_AUGMENTATION = True 

# --- PROCESSING LOOP ---
print("Starting image processing... This might take a while.")

# Iterate through each class directory in the raw data folder
for dir_ in os.listdir(DATA_DIR):
    # Skip hidden system files (like .DS_Store on macOS)
    if dir_.startswith('.'):
        continue
        
    class_path = os.path.join(DATA_DIR, dir_)
    
    # Ensure we are processing a directory
    if not os.path.isdir(class_path):
        continue

    print(f"Processing Class: {dir_}")

    # Iterate through each image in the class directory
    for img_path in os.listdir(class_path):
        # Filter for valid image extensions
        if not img_path.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        # 1. Read Image
        data_aux = []
        x_ = []
        y_ = []
        z_ = []

        full_path = os.path.join(class_path, img_path)
        img = cv2.imread(full_path)
        
        if img is None:
            print(f"Warning: Could not read {full_path}")
            continue

        # 2. Convert to RGB (OpenCV uses BGR, MediaPipe requires RGB)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 3. Process with MediaPipe to find hand landmarks
        results = hands.process(img_rgb)
        
        if results.multi_hand_landmarks:
            # Assume only one hand is present in the image
            for hand_landmarks in results.multi_hand_landmarks:
                ''' # --- VISUALIZATION ---
                if len(data) % 100 == 0:  # Show every 100th processed image
                    plt.figure() 
                    plt.title(f"Class: {dir_} - Example") 
                    
                    # Show hand landmarks on the image
                    mp_drawing.draw_landmarks(
                        img_rgb, 
                        hand_landmarks, 
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style()
                    )
                    
                    plt.imshow(img_rgb)
                    plt.show()
                '''
                # Collect raw coordinates
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    z = hand_landmarks.landmark[i].z
                    x_.append(x)
                    y_.append(y)
                    z_.append(z)

                    #Shows the coordinates of each landmark
                    #print(hand_landmarks.landmark[i])

                # --- NORMALIZATION ---
                # Normalize coordinates relative to the minimum x and y values
                # This makes the model invariant to the hand's position in the frame
                # z is normalized relative to its own min (depth relative to wrist)
                z_min = min(z_)
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    z = hand_landmarks.landmark[i].z
                    data_aux.append(x - min(x_))
                    data_aux.append(y - min(y_))
                    data_aux.append(z - z_min)

        # Only add data if hand was detected (data_aux is not empty)
        if len(data_aux) > 0:
            # Add original data
            data.append(data_aux)
            labels.append(dir_)
            
            # --- DATA AUGMENTATION (Optional) ---
            # Add slight variations to increase robustness
            if ENABLE_AUGMENTATION:
                # Augmentation 1: Add small noise
                augmented_1 = [coord + np.random.normal(0, 0.01) for coord in data_aux]
                data.append(augmented_1)
                labels.append(dir_)
                
                # Augmentation 2: Scale slightly
                scale_factor = np.random.uniform(0.95, 1.05)
                augmented_2 = [coord * scale_factor for coord in data_aux]
                data.append(augmented_2)
                labels.append(dir_)

# --- SAVE DATA ---
f = open(PICKLE_PATH, 'wb')
pickle.dump({'data': data, 'labels': labels}, f)
f.close()

print(f"Dataset processing completed! Saved to {PICKLE_PATH}")