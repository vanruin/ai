import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report
import joblib



base_model = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")


datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_gen = datagen.flow_from_directory(
    r"C:/Users/n0body/Desktop/model/datasets/Banana Leaf Spot Diseases (BananaLSD) Dataset for Classification of Banana Leaf Diseases Using Machine Learning/BananaLSD/OriginalSet",
    target_size=(224,224),
    batch_size=32,
    subset="training",
    class_mode="sparse",
    shuffle=False
)

val_gen = datagen.flow_from_directory(
    r"C:/Users/n0body/Desktop/model/datasets/Banana Leaf Spot Diseases (BananaLSD) Dataset for Classification of Banana Leaf Diseases Using Machine Learning/BananaLSD/OriginalSet",
    target_size=(224,224),
    batch_size=32,
    subset="validation",
    class_mode="sparse",
    shuffle=False
)


print("[INFO] Extracting features with MobileNetV2...")
X_train = base_model.predict(train_gen)
X_val = base_model.predict(val_gen)

y_train = train_gen.classes
y_val = val_gen.classes


print("[INFO] Training KNN classifier...")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)


print("[INFO] Evaluating model...")
y_pred = knn.predict(X_val)
print(classification_report(y_val, y_pred, target_names=list(train_gen.class_indices.keys())))


joblib.dump(knn, "banana_leaf_knn.pkl")
print("[INFO] Model saved as banana_leaf_knn.pkl")
