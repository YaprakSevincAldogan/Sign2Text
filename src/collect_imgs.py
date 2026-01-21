import os
import cv2

# --- CONFIGURATION ---
DATA_DIR = './data/raw_images'
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

number_of_classes = 3     # Total number of classes (e.g., A, B, C)
dataset_size = 100        # Number of images per class

# --- CAMERA SETUP ---
cap = cv2.VideoCapture(0)

# Loop through each class ID
for j in range(number_of_classes):
    #for j in range(1, 2):
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        break
    
    # Create a specific directory for the current class
    class_dir = os.path.join(DATA_DIR, str(j))
    if not os.path.exists(class_dir):
        os.makedirs(class_dir)

    print(f'Collecting data for class index {j}. Get ready!')

    # --- USER INTERACTION LOOP ---
    # Wait for user signal to start capturing
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Frame capture failed.")
            break
        
        # Display instructions on the frame
        cv2.putText(frame, f'Class: {j} | Press "Q" to start!', (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow('Frame', frame)
        
        # Break loop if 'Q' is pressed
        if cv2.waitKey(25) == ord('q'):
            break

    # --- CAPTURE LOOP ---
    # Start capturing images automatically
    counter = 0
    while counter < dataset_size:
        ret, frame = cap.read()
        if not ret:
            break
            
        cv2.imshow('Frame', frame)
        cv2.waitKey(25)
        
        # Save image to disk
        save_path = os.path.join(class_dir, f'{counter}.jpg')
        cv2.imwrite(save_path, frame)
        
        counter += 1
        print(f"Saved image: {save_path}")

cap.release()
cv2.destroyAllWindows()
print("All images collected successfully!")