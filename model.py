import cv2
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

def extract_features(img_path):
    """Extract HSV color histogram features from an image"""
    image = cv2.imread(img_path)
    if image is None:
        raise ValueError(f"Could not read image {img_path}")
    image = cv2.resize(image, (128, 128))  # resize all images
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8],
                        [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, hist).flatten()


dataset_path = r"C:\Users\n0body\Desktop\model\archive\Banana Disease Recognition Dataset"

features = []
labels = []
valid_exts = (".jpg", ".jpeg", ".png")

for main_folder in ["Augmented images", "Original Images"]:
    folder_path = os.path.join(dataset_path, main_folder)
    if not os.path.exists(folder_path):
        print(f"⚠️ Folder not found: {folder_path}")
        continue

    
    subfolders = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if os.path.isdir(os.path.join(folder_path, f))]

    for disease_parent in subfolders: 
        for disease_class in os.listdir(disease_parent):
            class_path = os.path.join(disease_parent, disease_class)
            if not os.path.isdir(class_path):
                continue

            print(f"Loading {disease_class} ...")

            for file in os.listdir(class_path):
                if not file.lower().endswith(valid_exts):
                    continue  

                img_path = os.path.join(class_path, file)
                try:
                    f = extract_features(img_path)
                    features.append(f)
                    labels.append(disease_class)
                except Exception as e:
                    print(f"Skipping {img_path}, error: {e}")

X = np.array(features)
y = np.array(labels)

print("✅ Dataset loaded")
print("Classes found:", set(labels))
print("Total samples loaded:", len(labels))


if len(labels) == 0:
    raise ValueError("No images loaded. Please check dataset path and folder names.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


knn = KNeighborsClassifier(n_neighbors=5)  # try 3, 5, 7
knn.fit(X_train, y_train)


y_pred = knn.predict(X_test)

print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


joblib.dump(knn, "banana_knn_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("💾 Model and scaler saved!")


def predict_image(img_path):
    feat = extract_features(img_path).reshape(1, -1)
    feat = scaler.transform(feat)
    pred = knn.predict(feat)[0]
    return pred

# Example usage: first image in Healthy Leaf folder
test_img = os.path.join(dataset_path, "Original Images", "Original Images", "Banana Healthy Leaf",
                        os.listdir(os.path.join(dataset_path, "Original Images", "Original Images", "Banana Healthy Leaf"))[0])
print("🔍 Prediction for test image:", predict_image(test_img))
