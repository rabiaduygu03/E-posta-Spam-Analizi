import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# 1) Temizlenmiş veriyi yükle
df = pd.read_csv("sms_spam_clean.csv")

# 2) X ve y değişkenlerini ayır
X = df["text"]
y = df["label_num"]

# 3) Train-test ayırma (%70 - %30)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

print("Eğitim veri sayısı:", X_train.shape[0])
print("Test veri sayısı:", X_test.shape[0])

# 4) TF-IDF vektörleştirici
tfidf = TfidfVectorizer(
    stop_words="english", 
    max_df=0.95, 
    min_df=2
)

# 5) Eğitim verisine fit et
X_train_tfidf = tfidf.fit_transform(X_train)

# 6) Test verisini aynı TF-IDF ile dönüştür
X_test_tfidf = tfidf.transform(X_test)

print("TF-IDF özellik sayısı:", X_train_tfidf.shape[1])
