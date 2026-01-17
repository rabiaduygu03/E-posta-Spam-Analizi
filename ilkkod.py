import pandas as pd

# --- DOSYAYI OKU ---
df = pd.read_csv("spam.csv", encoding="latin-1")

print("İlk 5 satır:")
print(df.head())

print("\nSütun bilgileri:")
print(df.info())

print("\nSınıf dağılımı (ham/spam):")
print(df['v1'].value_counts())
