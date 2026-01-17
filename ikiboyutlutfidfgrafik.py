import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import numpy as np

# 1) Temiz veri
df = pd.read_csv("sms_spam_clean.csv")
X = df["text"]
y = df["label_num"]

# 2) Train/Test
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

# 4) 2758 boyuttan 2 boyuta indir (SVD)
svd = TruncatedSVD(n_components=2, random_state=42)
X_2d = svd.fit_transform(X_train_tfidf)

# 5) Maske (numpy array olarak!)
ham_mask = (y_train == 0).to_numpy()   # ham
spam_mask = (y_train == 1).to_numpy()  # spam

# 6) Scatter plot
plt.figure(figsize=(8, 6))

plt.scatter(
    X_2d[ham_mask, 0],
    X_2d[ham_mask, 1],
    alpha=0.5,
    label="Ham"
)

plt.scatter(
    X_2d[spam_mask, 0],
    X_2d[spam_mask, 1],
    alpha=0.5,
    label="Spam"
)

plt.title("TF-IDF Özellik Uzayının 2 Boyuta İndirgenmiş Gösterimi")
plt.xlabel("Bileşen 1")
plt.ylabel("Bileşen 2")
plt.legend()
plt.tight_layout()
plt.show()
