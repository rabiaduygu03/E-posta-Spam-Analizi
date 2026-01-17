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
y = df["label_num"]   # 0 = ham (normal), 1 = spam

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

# 4) En iyi iki model
models = {
    "Linear SVM": LinearSVC(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42)
}

def plot_confusion_matrix(cm, model_name):
    """
    2x2 confusion matrix'i senin istediğin formatta çizer.
    cm: confusion_matrix çıktısı (2x2)
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    # 2x2 matrisi görselleştir
    im = ax.imshow(cm, interpolation="nearest")

    # Tick etiketleri
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal (Güvenli)", "Spam (Çöp)"])
    ax.set_yticklabels(["Gerçek Normal", "Gerçek Spam"])

    # Ekseni isimlendir
    ax.set_xlabel("Modelin Tahmini")
    ax.set_ylabel("Gerçek Durum")
    ax.set_title(f"{model_name} - Confusion Matrix")

    # Hücrelerin içine sayıları yaz
    # (TN, FP / FN, TP şeklinde)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm[i, j]
            ax.text(
                j, i, str(value),
                ha="center", va="center",
                fontsize=14, fontweight="bold"
            )

    plt.tight_layout()
    plt.show()


# 5) Her model için confusion matrix çiz
for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)

    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, name)
