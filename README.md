# Fake-News-Detection
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Sample dataset
data = {
    "news": [
        "Government announces new education policy",
        "Scientists discover a new planet",
        "School exams will start next month",
        "Company launches a new mobile phone",
        "Aliens secretly control the government",
        "Miracle medicine makes everyone immortal",
        "Celebrity becomes president of the moon",
        "Drinking magic water gives superpowers",
        "University announces scholarship program",
        "New technology improves internet speed"
    ],
    "label": [
        "REAL", "REAL", "REAL", "REAL", "FAKE",
        "FAKE", "FAKE", "FAKE", "REAL", "REAL"
    ]
}

df = pd.DataFrame(data)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    df["news"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

# Create machine learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression())
])

# Train model
model.fit(X_train, y_train)

# Predict news
print("FAKE NEWS DETECTION SYSTEM")

while True:
    text = input("\nEnter news (or type exit): ")

    if text.lower() == "exit":
        print("Thank you!")
        break

    prediction = model.predict([text])

    print("Prediction:", prediction[0], "NEWS")
