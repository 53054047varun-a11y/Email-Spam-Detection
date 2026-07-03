import joblib
import pandas as pd
data = pd.read_csv("data/spam.csv", encoding="latin-1")
data = data.drop(columns=["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"])
data = data.rename(columns={"v1": "label", "v2": "message"})
data["label"] = data["label"].map({"ham": 0, "spam": 1})
print(data.head())
print(data.columns)
from sklearn.model_selection import train_test_split
X = data["message"]
y = data["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42)
print("Training Data:", len(X_train))
print("Testing Data:", len(X_test))
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)
print("Training Matrix Shape:", X_train.shape)
print("Testing Matrix Shape:", X_test.shape)
from sklearn.naive_bayes import MultinomialNB
model = MultinomialNB()
model.fit(X_train, y_train)
print("Model trained successfully!")
from sklearn.metrics import accuracy_score
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
joblib.dump(model, "model/spam_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")
print("Model saved successfully!")