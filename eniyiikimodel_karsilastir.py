import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

# 1) Veriyi yükle
df = pd.read_csv("sms_spam_clean.csv")
X = df["text"]
y = df["label_num"]

# 2) Train / Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# 3) TF-IDF
tfidf = TfidfVectorizer(stop_words="english", max_df=0.95, min_df=2)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)

# 4) Modeller
models = {
    "Linear SVM": LinearSVC(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42)
}

cm_results = {}

# Her model için confusion matrix hesapla
for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)

    cm = confusion_matrix(y_test, y_pred)
    TN, FP, FN, TP = cm.ravel()
    cm_results[name] = [TP, TN, FP, FN]

# 5) Grafik çizin
labels = ["TP", "TN", "FP", "FN"]
x = np.arange(len(labels))  # 4 bar grubu
width = 0.35                # bar genişliği

svm_vals = cm_results["Linear SVM"]
rf_vals  = cm_results["Random Forest"]

plt.figure(figsize=(10, 6))

bars1 = plt.bar(x - width/2, svm_vals, width, label="Linear SVM")
bars2 = plt.bar(x + width/2, rf_vals, width, label="Random Forest")

# Barların üzerine değer yaz
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width()/2,
            height + 5,
            f"{int(height)}",
            ha='center', va='bottom'
        )

plt.xticks(x, labels)
plt.ylabel("Adet")
plt.title("Linear SVM ve Random Forest – TP / TN / FP / FN Karşılaştırması")
plt.legend()
plt.tight_layout()
plt.show()
