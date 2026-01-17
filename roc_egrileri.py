import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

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

# 4) Tüm 6 model
models = {
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, n_jobs=-1, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

fpr_dict = {}
tpr_dict = {}
auc_dict = {}

for name, model in models.items():
    model.fit(X_train_tfidf, y_train)

    # ROC için skor
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test_tfidf)[:, 1]
    else:
        y_score = model.decision_function(X_test_tfidf)

    fpr, tpr, _ = roc_curve(y_test, y_score)
    auc = roc_auc_score(y_test, y_score)

    fpr_dict[name] = fpr
    tpr_dict[name] = tpr
    auc_dict[name] = auc

# --- 1) Genel ROC grafiği ---
plt.figure(figsize=(8, 6))

for name in models.keys():
    plt.plot(fpr_dict[name], tpr_dict[name],
             label=f"{name} (AUC={auc_dict[name]:.3f})")

# Rastgele sınıflandırma çizgisi
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate (Yanlış Pozitif Oranı)")
plt.ylabel("True Positive Rate (Doğru Pozitif Oranı)")
plt.title("ROC Eğrileri - 6 Modelin Karşılaştırması (Genel)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

# --- 2) Yakınlaştırılmış ROC grafiği (detay) ---
plt.figure(figsize=(8, 6))

for name in models.keys():
    plt.plot(fpr_dict[name], tpr_dict[name],
             label=f"{name} (AUC={auc_dict[name]:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--")

# Sadece ilginç kısmı göster: düşük FPR, yüksek TPR
plt.xlim(0.0, 0.3)
plt.ylim(0.7, 1.01)

plt.xlabel("False Positive Rate (Yanlış Pozitif Oranı)")
plt.ylabel("True Positive Rate (Doğru Pozitif Oranı)")
plt.title("ROC Eğrileri - 6 Model (Yakınlaştırılmış Bölge)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
