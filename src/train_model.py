import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --- LOAD DATA ---
data_dict = pickle.load(open('./data/data.pickle', 'rb'))

data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])

# --- TRAIN/TEST SPLIT ---
# 80% training, 20% testing
x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels)

# --- MODEL TRAINING ---
model = RandomForestClassifier()
model.fit(x_train, y_train)

# --- EVALUATION ---
y_predict = model.predict(x_test)
score = accuracy_score(y_predict, y_test)

print(f'{score * 100}% of samples were classified correctly !')

# --- SAVE MODEL ---
f = open('./model/model.p', 'wb')
pickle.dump({'model': model}, f)
f.close()
print("Model saved successfully!")