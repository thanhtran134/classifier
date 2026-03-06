import pandas as pd
from src.preprocessing import preprocess_text
from sklearn.model_selection import train_test_split
from src.model import build_model
from src.evaluation import evaluate_model
import joblib
import yaml

# Load configuration
with open("src/config.yaml", "r") as f:
    config = yaml.safe_load(f)
#1.  Load and preprocess data
df = pd.read_csv(config["data"]["train_path"], sep="\t", header=None, names=["label", "text"])
df["text"] = df["text"].apply(preprocess_text)

#2. Encode labels
df["label"] = df["label"].map({"ham": 0, "spam": 1})

#3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label"], test_size=0.2, random_state=config["data"]["random_state"], stratify=df["label"]) 
#random_state for reproducibility, stratify to maintain class distribution 

#4. Build 
model = build_model(config)

#5. Train model
model.fit(X_train, y_train)

#^6. Save model
joblib.dump(model, config["output"]["model_path"])

#7. Evaluate model
metrics = evaluate_model(model, X_test, y_test)
print(f"Accuracy: {metrics['accuracy']:.4f}")
print("Classification Report:")
print(metrics['report'])
print("Confusion Matrix:")
print(metrics['confusion_matrix'])