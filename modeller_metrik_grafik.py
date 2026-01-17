import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import matplotlib.pyplot as plt
import numpy as np

# 1) Veriyi yükle
df = pd.read_csv("sms_spam_clean.csv")

X = df["text"]
y = df["label_num"]

# 2) Train / Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# 3) TF-IDF
tfidf = TfidfVectorizer(
    stop_words="english",
    max_df=0.95,
    min_df=2
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)

# 4) Modeller
models = {
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, n_jobs=-1, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

results = []

for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
    rec  = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    f1   = f1_score(y_test, y_pred, pos_label=1, zero_division=0)

    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1
    })

results_df = pd.DataFrame(results)

print("Metri̇k tablosu:")
print(results_df.to_string(index=False))

# 5) Grafik: 4 metrik için bar grafikleri (değerler yazılı)

metrics = ["Accuracy", "Precision", "Recall", "F1"]

for metric in metrics:
    plt.figure(figsize=(8, 5))
    x = np.arange(len(results_df))
    values = results_df[metric]

    bars = plt.bar(x, values)

    # Her barın üstüne değer yaz
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,  # X konumu: barın ortası
            height + 0.01,                      # Y konumu: barın biraz üstü
            f"{height:.3f}",                    # 3 basamaklı yaz
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.xticks(x, results_df["Model"], rotation=45, ha="right")
    plt.ylim(0, 1.12)
    plt.ylabel(metric)
    plt.title(f"Modellere Göre {metric} Karşılaştırması")
    plt.tight_layout()
    plt.show()
