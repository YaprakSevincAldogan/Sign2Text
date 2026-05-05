import pickle
import numpy as np
import time
import psutil
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --- START TIMER AND MEMORY TRACKING ---
start_time = time.time()
process = psutil.Process(os.getpid())
start_memory = process.memory_info().rss / 1024 / 1024  # Convert to MB

# --- LOAD DATA ---
data_dict = pickle.load(open('./data/data.pickle', 'rb'))

# Filter out inconsistent samples (keep only 42 features = 1 hand detected)
data = []
labels = []
for sample, label in zip(data_dict['data'], data_dict['labels']):
    if len(sample) == 63:
        data.append(sample)
        labels.append(label)

data = np.asarray(data)
labels = np.asarray(labels)
print(f"Loaded {len(data)} samples with {data.shape[1]} features each")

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

# --- SAVE MODEL AND SPLIT INFO ---
# Save the model
f = open('./model/model.p', 'wb')
pickle.dump({'model': model}, f)
f.close()

# Save test set for later evaluation (so results are consistent!)
test_data = {
    'x_test': x_test,
    'y_test': y_test
}
f = open('./model/test_data.p', 'wb')
pickle.dump(test_data, f)
f.close()

print("Model saved to './model/model.p'")
print("Test data saved to './model/test_data.p'")

# --- PERFORMANCE SUMMARY ---
end_time = time.time()
end_memory = process.memory_info().rss / 1024 / 1024  # Convert to MB
total_time = end_time - start_time
memory_used = end_memory - start_memory

print(f"\n{'TRAINING COMPLETE':^60}")
print("="*60)
print(f"Total training time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
print(f"Memory usage: {end_memory:.2f} MB (increased by {memory_used:.2f} MB)")
print(f"Samples processed: {len(data)}")
print(f"Time per sample: {total_time/len(data)*1000:.2f} ms")
print("="*60)