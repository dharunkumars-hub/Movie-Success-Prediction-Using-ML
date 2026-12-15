import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE


# 1. Load Dataset
DATA_PATH = "data/indian_movies_dataset_big.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)
print(df.head())


# 2. Feature Selection
X = df[["movie_name", "genre", "budget", "imdb_rating", "runtime"]]
y = df["result"]


# 3. Encode Target
label_encoder = LabelEncoder()
df["result"] = label_encoder.fit_transform(df["result"])
print(df)
os.makedirs("models", exist_ok=True)

joblib.dump(label_encoder, "models/label_encoder.pkl")


# 4. Preprocessing
numeric_features = ["budget", "imdb_rating", "runtime"]
categorical_features = ["genre"]

numeric_transformer = SimpleImputer(strategy="median")

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# 5. Model
model = RandomForestClassifier(
    n_estimators=600,
    max_depth=25,
    random_state=42
)


# 6. Full Pipeline
pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("smote", SMOTE(random_state=42)),
    ("model", model)
])


# 7. Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 8. Cross Validation
print("\nRunning Cross Validation...")

cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5)

print("Cross Validation Accuracy:", cv_scores.mean())



# 9. Train Model
print("\nTraining model...")

pipeline.fit(X_train, y_train)


# 10. Predictions
y_pred = pipeline.predict(X_test)


# 11. Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# 12. Save Model
joblib.dump(pipeline, "models/rf_model.pkl")

print("\nModel saved to models/rf_model.pkl")