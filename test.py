import numpy as np
import joblib
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image


base_model = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")


knn = joblib.load("banana_leaf_knn.pkl")   # Make sure you saved this during training
class_labels = ['cordana', 'healthy', 'pestalotiopsis', 'sigatoka']  # same order as training


img_path = input("Enter the path of the banana leaf image: ")


img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)


features = base_model.predict(img_array)


pred_class = knn.predict(features)[0]
print(f"\nPredicted Class: {class_labels[pred_class]}")
