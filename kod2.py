import pandas as pd

df = pd.read_csv("spam.csv", encoding="latin-1")

# 1) Temel istatistikler
print("\n--- Veri Özet Bilgisi ---")
print(df.info())

# 2) Eksik değer sayıları
print("\n--- Eksik Değer Sayıları ---")
print(df.isnull().sum())

# 3) Label (ham/spam) dağılımı yüzdeleri
print("\n--- Sınıf Dağılımı (Yüzde) ---")
print(df['v1'].value_counts(normalize=True) * 100)

# 4) Mesaj uzunluğu istatistikleri
df["length"] = df["v2"].astype(str).apply(len)

print("\n--- Mesaj Uzunluğu İstatistikleri ---")
print(df["length"].describe())

# 5) Ham vs Spam uzunluk farkı
print("\n--- Ham / Spam Ortalama Mesaj Uzunlukları ---")
print(df.groupby("v1")["length"].mean())

# 6) En kısa ve en uzun mesajlar
print("\n--- En Kısa Mesajlar ---")
print(df.nsmallest(5, "length")[["v1", "v2", "length"]])

print("\n--- En Uzun Mesajlar ---")
print(df.nlargest(5, "length")[["v1", "v2", "length"]])

# 7) Tekrar eden satır var mı?
print("\n--- Tekrar Eden Satır Sayısı ---")
print(df.duplicated().sum())
