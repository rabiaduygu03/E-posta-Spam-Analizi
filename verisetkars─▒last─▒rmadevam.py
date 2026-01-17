import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re

# -------------------------------------------
# 1) Veri Yükle
# -------------------------------------------
df = pd.read_csv("sms_spam_clean.csv", encoding="latin-1")

# -------------------------------------------
# 2) Feature Engineering
# -------------------------------------------

# Büyük Harf Oranı
df["uppercase_ratio"] = df["text"].apply(
    lambda x: sum(1 for c in x if c.isupper()) / len(x)
)

# Ünlem Sayısı
df["exclamation_count"] = df["text"].str.count("!")

# Kelime Sayısı
df["word_count"] = df["text"].apply(lambda x: len(x.split()))

# Link İçerip İçermediği
df["contains_link"] = df["text"].str.contains(r"http|www|\.com", regex=True, case=False)


# -------------------------------------------
# 3) GRAFİKLER
# -------------------------------------------

# ========== A) Uppercase Ratio Grafik ==========

plt.figure(figsize=(8,5))
sns.barplot(x="label", y="uppercase_ratio", data=df, palette=["skyblue","salmon"])
plt.title("Ham vs Spam — Büyük Harf Oranı")
plt.xlabel("Sınıf")
plt.ylabel("Büyük Harf Oranı")
plt.show()


# ========== B) Exclamation Count Grafik ==========

plt.figure(figsize=(8,5))
sns.barplot(x="label", y="exclamation_count", data=df, palette=["skyblue","salmon"])
plt.title("Ham vs Spam — Ünlem Sayısı")
plt.xlabel("Sınıf")
plt.ylabel("Ünlem Sayısı")
plt.show()


# ========== C) Word Count Grafik ==========

plt.figure(figsize=(8,5))
sns.barplot(x="label", y="word_count", data=df, palette=["skyblue","salmon"])
plt.title("Ham vs Spam — Kelime Sayısı")
plt.xlabel("Sınıf")
plt.ylabel("Ortalama Kelime Sayısı")
plt.show()


# ========== D) Link İçerme Oranı Grafik (Bar Chart) ==========

plt.figure(figsize=(8,5))
df.groupby("label")["contains_link"].mean().plot(
    kind="bar",
    color=["skyblue", "salmon"]
)
plt.title("Ham vs Spam — Link İçerme Oranı")
plt.xlabel("Sınıf")
plt.ylabel("Oran")
plt.xticks(rotation=0)
plt.show()
