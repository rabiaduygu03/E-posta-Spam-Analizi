import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("sms_spam_clean.csv", encoding="latin-1")

# Sınıf dağılımı
df["label"].value_counts().plot(kind="bar", color=["skyblue","salmon"])
plt.title("Ham vs Spam Dağılımı (Temizlenmiş Veri)")
plt.xlabel("Sınıf")
plt.ylabel("Adet")
plt.show()

# Mesaj uzunluğu histogramı
plt.hist(df["length"], bins=50, edgecolor="black")
plt.title("Mesaj Uzunluğu Dağılımı (Temizlenmiş Veri)")
plt.xlabel("Uzunluk")
plt.ylabel("Frekans")
plt.show()
