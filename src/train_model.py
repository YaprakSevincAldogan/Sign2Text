import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --- LOAD DATA ---
data_dict = pickle.load(open('./data/data.pickle', 'rb'))

data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])

# --- TRAIN/VAL/TEST SPLIT ---
# First split: 70% train, 30% temp (for val+test)
x_train, x_temp, y_train, y_temp = train_test_split(
    data, labels, test_size=0.3, shuffle=True, stratify=labels, random_state=42
)

# Second split: 15% val, 15% test (50-50 split of the 30%)
x_val, x_test, y_val, y_test = train_test_split(
    x_temp, y_temp, test_size=0.5, shuffle=True, stratify=y_temp, random_state=42
)

print(f"Dataset split: Train={len(x_train)}, Val={len(x_val)}, Test={len(x_test)}")

# --- MODEL TRAINING ---
model = RandomForestClassifier(random_state=42)
model.fit(x_train, y_train)

# --- EVALUATION ---
# Validation accuracy (for monitoring during development)
y_val_predict = model.predict(x_val)
val_score = accuracy_score(y_val, y_val_predict)
print(f'Validation accuracy: {val_score * 100:.2f}%')

# Test accuracy (final performance metric)
y_test_predict = model.predict(x_test)
test_score = accuracy_score(y_test, y_test_predict)
print(f'Test accuracy: {test_score * 100:.2f}%')

# --- SAVE MODEL ---
f = open('./model/model.p', 'wb')
pickle.dump({'model': model}, f)
f.close()
print("Model saved successfully!")