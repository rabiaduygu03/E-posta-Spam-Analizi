import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --- VERİLERİN (Görselden Birebir Aldım) ---
# Yapı: [[TN (Normal-Normal), FP (Normal-Spam)], 
#        [FN (Spam-Normal),   TP (Spam-Spam)]]

# Linear SVM Değerleri
cm_svm = np.array([[1353, 2],
                   [27, 169]])

# Random Forest Değerleri
cm_rf = np.array([[1347, 8],
                  [35, 161]])

# --- GÖRSELLEŞTİRME KODU ---
# 1 satır, 2 sütunluk bir çizim alanı oluşturuyoruz (Yan yana dursunlar diye)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Renk paleti notu: Görselindeki gibi yeşil tonları için 'Greens' kullandım.

# 1. GRAFİK: Linear SVM
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Greens', cbar=False, ax=axes[0],
            xticklabels=['Normal (Güvenli)', 'Spam (Çöp)'],
            yticklabels=['Gerçek Normal', 'Gerçek Spam'],
            annot_kws={"size": 16, "weight": "bold"}) # Sayıları büyüttüm ve kalınlaştırdım

axes[0].set_title('Linear SVM - Confusion Matrix', fontsize=14, weight='bold')
axes[0].set_xlabel('Modelin Tahmini', fontsize=12)
axes[0].set_ylabel('Gerçek Durum', fontsize=12)


# 2. GRAFİK: Random Forest
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', cbar=False, ax=axes[1],
            xticklabels=['Normal (Güvenli)', 'Spam (Çöp)'],
            yticklabels=['Gerçek Normal', 'Gerçek Spam'],
            annot_kws={"size": 16, "weight": "bold"})

axes[1].set_title('Random Forest - Confusion Matrix', fontsize=14, weight='bold')
axes[1].set_xlabel('Modelin Tahmini', fontsize=12)
axes[1].set_ylabel('') # İkincide tekrar 'Gerçek Durum' yazmaya gerek yok, temiz dursun.

plt.tight_layout() # Grafiklerin birbirine girmesini engeller
plt.show()