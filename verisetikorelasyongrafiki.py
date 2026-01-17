import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1) Temiz veriyi yükle
df = pd.read_csv("sms_spam_clean.csv")

# 2) Sayısal özellikleri yeniden oluştur (emin olmak için):

df["uppercase_ratio"] = df["text"].apply(
    lambda x: sum(1 for c in x if c.isupper()) / len(x)
)

df["exclamation_count"] = df["text"].str.count("!")
df["word_count"] = df["text"].apply(lambda x: len(x.split()))
df["digit_count"] = df["text"].str.count(r"\d")
df["length"] = df["text"].str.len()
df["contains_link"] = df["text"].str.contains(r"http|www|\.com", regex=True).astype(int)

# 3) Korelasyon matrisi için sadece sayısal sütunları seç
numerical_cols = [
    "label_num",
    "length",
    "word_count",
    "uppercase_ratio",
    "exclamation_count",
    "digit_count",
    "contains_link",
]

corr = df[numerical_cols].corr()

# 4) Korelasyon matrisi görselleştir
plt.figure(figsize=(10, 7))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Sayısal Özelliklerin Korelasyon Matrisi")
plt.show()
