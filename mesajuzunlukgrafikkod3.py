import pandas as pd
import matplotlib.pyplot as plt

# Veri setini yükleyelim
df = pd.read_csv("spam.csv", encoding="latin-1")

# Mesaj uzunluğu sütunu oluşturalım
df["length"] = df["v2"].astype(str).apply(len)

# Histogram çizimi
plt.figure(figsize=(10, 6))
plt.hist(df["length"], bins=50, edgecolor="black")
plt.title("Mesaj Uzunluğu Dağılımı")
plt.xlabel("Mesaj Uzunluğu (Karakter)")
plt.ylabel("Frekans")
plt.grid(axis='y', linestyle='--', alpha=0.6)

plt.show()
