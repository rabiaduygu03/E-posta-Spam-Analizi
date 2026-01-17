import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# 1) VERİYİ YÜKLE
# -----------------------------
df = pd.read_csv("spam.csv", encoding="latin-1")
df["length"] = df["v2"].astype(str).apply(len)

# -----------------------------
# 2) SINIF DAĞILIMI (BAR CHART)
# -----------------------------
df["v1"].value_counts().plot(kind='bar', color=["skyblue", "salmon"])
plt.title("Ham vs Spam Dağılımı")
plt.xlabel("Sınıf")
plt.ylabel("Adet")
plt.show()

# -----------------------------
# 3) MESAJ UZUNLUĞU HISTOGRAMI
# -----------------------------
plt.hist(df["length"], bins=50, color="purple")
plt.title("Mesaj Uzunluğu Dağılımı")
plt.xlabel("Uzunluk")
plt.ylabel("Frekans")
plt.show()

# -----------------------------
# 4) HAM vs SPAM UZUNLUK KARŞILAŞTIRMA HISTOGRAMI
# -----------------------------
plt.figure(figsize=(10,6))
plt.hist(df[df["v1"]=="ham"]["length"], bins=50, alpha=0.5, label="Ham")
plt.hist(df[df["v1"]=="spam"]["length"], bins=50, alpha=0.5, label="Spam")
plt.title("Ham / Spam Mesaj Uzunluğu Histogramı")
plt.xlabel("Mesaj Uzunluğu")
plt.ylabel("Frekans")
plt.legend()
plt.show()

# -----------------------------
# 5) BOX PLOT (Ham vs Spam)
# -----------------------------
sns.boxplot(x="v1", y="length", data=df)
plt.title("Ham vs Spam Mesaj Uzunluğu Boxplot")
plt.show()

# -----------------------------
# 6) WORD CLOUD (Ham ve Spam)
# -----------------------------

from wordcloud import WordCloud
import matplotlib.pyplot as plt

# Ham mesajlar
ham_text = " ".join(df[df["v1"] == "ham"]["v2"])

# Spam mesajlar
spam_text = " ".join(df[df["v1"] == "spam"]["v2"])

plt.figure(figsize=(14, 6))

# --- HAM Word Cloud ---
plt.subplot(1, 2, 1)
ham_wc = WordCloud(width=600, height=400, background_color="white").generate(ham_text)
plt.imshow(ham_wc, interpolation='bilinear')
plt.title("Ham Word Cloud", fontsize=16)
plt.axis("off")

# --- SPAM Word Cloud ---
plt.subplot(1, 2, 2)
spam_wc = WordCloud(width=600, height=400, background_color="white", colormap="Reds").generate(spam_text)
plt.imshow(spam_wc, interpolation='bilinear')
plt.title("Spam Word Cloud", fontsize=16)
plt.axis("off")

plt.tight_layout()
plt.show()
