import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# 1) Temiz veriyi yükle
df = pd.read_csv("sms_spam_clean.csv")

# 2) Sayısal özellikleri oluştur (yoksa)
df["length"] = df["text"].str.len()
df["word_count"] = df["text"].str.split().apply(len)
df["uppercase_ratio"] = df["text"].apply(
    lambda x: sum(1 for c in x if c.isupper()) / len(x) if len(x) > 0 else 0
)
df["exclamation_count"] = df["text"].str.count("!")
df["digit_count"] = df["text"].str.count(r"\d")
df["contains_link"] = df["text"].str.contains(r"http|www", case=False, regex=True).astype(int)

# 3) Hedef ile korelasyon matrisi
features = ["length", "word_count", "uppercase_ratio", "exclamation_count",
            "digit_count", "contains_link"]

corr_matrix = df[["label_num"] + features].corr()

# Sadece label_num sütununu al, ama heatmap görünümü için transpose edelim
target_corr = corr_matrix[["label_num"]].loc[features]

# 4) Heatmap çiz
plt.figure(figsize=(6, 5))
sns.heatmap(target_corr, annot=True, cmap="coolwarm", center=0)
plt.title("Özelliklerin Hedef Değişken (label_num) ile Korelasyonu")
plt.xlabel("Hedef Değişken")
plt.ylabel("Özellikler")
plt.tight_layout()
plt.show()
