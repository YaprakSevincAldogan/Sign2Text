import pickle
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, precision_score, recall_score, f1_score

print("="*60)
print("LOADING MODEL AND TEST DATA")
print("="*60)

# Load trained model
model_dict = pickle.load(open('./model/model.p', 'rb'))
model = model_dict['model']
print("✓ Model loaded from './model/model.p'")

# Load test set (saved during training)
test_dict = pickle.load(open('./model/test_data.p', 'rb'))
x_test = test_dict['x_test']
y_test = test_dict['y_test']
print(f"✓ Test data loaded: {len(x_test)} samples")

# --- PREDICT ON TEST SET ---
print("\n" + "="*60)
print("EVALUATING ON TEST SET")
print("="*60)

y_test_predict = model.predict(x_test)
test_score = accuracy_score(y_test, y_test_predict)

# --- METRICS ---
precision = precision_score(y_test, y_test_predict, average='weighted', zero_division=0)
recall = recall_score(y_test, y_test_predict, average='weighted', zero_division=0)
f1 = f1_score(y_test, y_test_predict, average='weighted', zero_division=0)

print(f"\nTest Set Metrics:")
print(f"  Accuracy:  {test_score * 100:.2f}%")
print(f"  Precision: {precision * 100:.2f}%")
print(f"  Recall:    {recall * 100:.2f}%")
print(f"  F1-Score:  {f1 * 100:.2f}%")

# --- CONFUSION MATRIX ---
print(f"\n{'Confusion Matrix:':^60}")
print("-"*60)
conf_matrix = confusion_matrix(y_test, y_test_predict)
print(conf_matrix)

# --- CLASSIFICATION REPORT ---
print(f"\n{'Classification Report:':^60}")
print("-"*60)
print(classification_report(y_test, y_test_predict, zero_division=0))

# --- PER-CLASS ACCURACY ---
print(f"\n{'Per-Class Accuracy:':^60}")
print("-"*60)
unique_classes = sorted(set(y_test))
for cls in unique_classes:
    cls_mask = y_test == cls
    cls_correct = (y_test[cls_mask] == y_test_predict[cls_mask]).sum()
    cls_total = cls_mask.sum()
    cls_accuracy = (cls_correct / cls_total * 100) if cls_total > 0 else 0
    
    # Map class number to letter/digit
    class_labels = {
        '0': 'A', '1': 'B', '2': 'C', '3': 'D', '4': 'E', '5': 'F',
        '6': 'G', '7': 'H', '8': 'I', '9': 'J', '10': 'K', '11': 'L',
        '12': 'M', '13': 'N', '14': 'O', '15': 'P', '16': 'Q', '17': 'R',
        '18': 'S', '19': 'T', '20': 'U', '21': 'V', '22': 'W', '23': 'X',
        '24': 'Y', '25': 'Z',
        '26': '0', '27': '1', '28': '2', '29': '3', '30': '4', '31': '5',
        '32': '6', '33': '7', '34': '8', '35': '9'
    }
    label = class_labels.get(cls, cls)
    print(f"  Class {cls:>2} ({label}): {cls_accuracy:6.2f}%")

print("="*60)
print("EVALUATION COMPLETE")
print("="*60)
print("\n✅ These results are consistent - same test set every time!")
print("💡 To retrain the model, run: python train_model.py")
