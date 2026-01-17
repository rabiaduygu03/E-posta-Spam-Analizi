import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np  # BUNU EKLEDİK

# 1) Temiz veriyi yükle
df = pd.read_csv("sms_spam_clean.csv")

X = df["text"]
y = df["label_num"]

# 2) Train/Test ayır
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# 3) TF-IDF
tfidf = TfidfVectorizer(
    stop_words="english",
    max_df=0.95,
    min_df=2
)

X_train_tfidf = tfidf.fit_transform(X_train)
feature_names = tfidf.get_feature_names_out()

# >>> BURASI ÖNEMLİ: maskeleri numpy array'e çeviriyoruz <<<

spam_mask = (y_train == 1).to_numpy()  # veya y_train.values == 1
ham_mask  = (y_train == 0).to_numpy()

# 4) Spam ve Ham için ortalama TF-IDF değerlerini hesapla
spam_mean = X_train_tfidf[spam_mask].mean(axis=0).A1  # 1 = spam
ham_mean  = X_train_tfidf[ham_mask].mean(axis=0).A1   # 0 = ham

# En önemli 20 spam kelimesi
top_n = 20
spam_top_idx = np.argsort(spam_mean)[-top_n:]
spam_top_words = feature_names[spam_top_idx]
spam_top_scores = spam_mean[spam_top_idx]

# En önemli 20 ham kelimesi
ham_top_idx = np.argsort(ham_mean)[-top_n:]
ham_top_words = feature_names[ham_top_idx]
ham_top_scores = ham_mean[ham_top_idx]

# 5) SPAM kelimeleri için bar grafiği
plt.figure(figsize=(10, 6))
plt.barh(range(top_n), spam_top_scores, align="center")
plt.yticks(range(top_n), spam_top_words)
plt.xlabel("Ortalama TF-IDF Skoru")
plt.title("En Önemli 20 Spam Kelimesi (TF-IDF'e göre)")
plt.tight_layout()
plt.show()

# 6) HAM kelimeleri için bar grafiği
plt.figure(figsize=(10, 6))
plt.barh(range(top_n), ham_top_scores, align="center")
plt.yticks(range(top_n), ham_top_words)
plt.xlabel("Ortalama TF-IDF Skoru")
plt.title("En Önemli 20 Ham Kelimesi (TF-IDF'e göre)")
plt.tight_layout()
plt.show()
