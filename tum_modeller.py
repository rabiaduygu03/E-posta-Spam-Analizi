import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# 1) Veriyi yükle
df = pd.read_csv("sms_spam_clean.csv")

X = df["text"]
y = df["label_num"]   # 0 = ham, 1 = spam

# 2) Train / Test ayır (aynı oran: %70 eğitim, %30 test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("Eğitim veri sayısı:", X_train.shape[0])
print("Test veri sayısı   :", X_test.shape[0])

# 3) TF-IDF vektörleştirme
tfidf = TfidfVectorizer(
    stop_words="english",
    max_df=0.95,
    min_df=2
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)

print("TF-IDF özellik sayısı:", X_train_tfidf.shape[1])

# 4) Modelleri tanımla
models = {
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, n_jobs=-1, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

results = []

# 5) Her modeli eğit ve değerlendir
for name, model in models.items():
    print("\n" + "="*60)
    print(f"Model: {name}")
    print("="*60)

    # Eğit
    model.fit(X_train_tfidf, y_train)

    # Tahminler
    y_pred = model.predict(X_test_tfidf)

    # Metrikler
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
    rec  = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    f1   = f1_score(y_test, y_pred, pos_label=1, zero_division=0)

    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")

    print("\nSınıflandırma Raporu (classification_report):")
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"], zero_division=0))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Sonuçları tablo için kaydet
    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1
    })

# 6) Tüm modellerin karşılaştırma tablosu
results_df = pd.DataFrame(results).sort_values(by="F1", ascending=False)
print("\n" + "#"*60)
print("TÜM MODELLERİN KARŞILAŞTIRMA TABLOSU")
print("#"*60)
print(results_df.to_string(index=False))
