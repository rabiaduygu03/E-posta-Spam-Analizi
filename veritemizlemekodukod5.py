import pandas as pd

# 1) Ham veriyi yükle
df = pd.read_csv("spam.csv", encoding="latin-1")

print("İlk hali (ham veri) shape:", df.shape)  # (5572, 5)

# 2) Gereksiz sütunları sil (Unnamed: 2,3,4)
# Sütun isimlerine göre direkt silebiliriz:
columns_to_drop = ["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"]
df = df.drop(columns=columns_to_drop)

print("Gereksiz sütunları sildikten sonra shape:", df.shape)  # (5572, 2)

# 3) Sütun isimlerini daha anlamlı yap: v1 -> label, v2 -> text
df = df.rename(columns={"v1": "label", "v2": "text"})

print("\nSütun isimleri değiştirildi:")
print(df.head())

# 4) Tekrar eden satırları sil (tam satır bazında)
before_dups = df.shape[0]
df = df.drop_duplicates()
after_dups = df.shape[0]

print(f"\nDuplicate temizliği: önce {before_dups} satır, sonra {after_dups} satır")
print(f"Silinen duplicate satır sayısı: {before_dups - after_dups}")

# 5) Eksik değer kontrolü (label ve text için)
print("\nEksik değer sayıları:")
print(df[["label", "text"]].isnull().sum())

# Eğer olsaydı, şöyle silebilirdik (ama büyük ihtimalle 0 çıkacak):
df = df.dropna(subset=["label", "text"])

# 6) Label'ı sayısal hale getirme (ham=0, spam=1)
df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

print("\nLabel ve label_num örnekleri:")
print(df[["label", "label_num"]].head())

# 7) (Opsiyonel) Mesaj uzunluğunu tekrar ekleyebiliriz
df["length"] = df["text"].astype(str).apply(len)

print("\nTemizlenmiş verinin genel özeti:")
print(df.info())

print("\nSınıf dağılımı (label_num):")
print(df["label_num"].value_counts())

# 8) (Opsiyonel) Temizlenmiş veriyi yeni CSV'ye kaydet
df.to_csv("sms_spam_clean.csv", index=False)
print("\nTemiz verisetini 'sms_spam_clean.csv' olarak kaydettim.")
