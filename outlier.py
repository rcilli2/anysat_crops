from sklearn.ensemble import IsolationForest
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd 

df_all = pd.read_csv("embedding_table.csv")

# X = matrice di feature (es. da DataFrame, shape: [220000, 768])
X = df_all[[f'band_{i+1}' for i in range(768,1536)]].dropna().values

# Addestramento Isolation Forest
iso = IsolationForest(
    n_estimators=100,
    max_samples='auto',
    contamination=0.01,  # ≈1% outlier stimati
    random_state=42,
    n_jobs=-1
)
iso.fit(X)

# Etichette di outlier su X (facoltativo, per analisi)
outlier_labels = iso.predict(X)  # -1 = outlier, 1 = inlier
outlier_scores = iso.decision_function(X)  # più negativo = più anomalo

print(f"Outlier rilevati: {np.sum(outlier_labels == -1)} / {X.shape[0]}")

# Istogramma dei punteggi
plt.hist(outlier_scores, bins=50)
plt.title("Distribuzione dei punteggi di anomalia")
plt.xlabel("Isolation Forest Score")
plt.ylabel("Frequenza")
plt.grid(True)
plt.show()



import rasterio
import numpy as np
from time import time

t0 = time()

# === Carica raster ===
raster_path = "full_embedding_lesina_2025.tif"
with rasterio.open(raster_path) as src:
    img = src.read()  # shape: (bands, height, width)
    transform = src.transform
    crs = src.crs
    profile = src.profile
    height, width = src.height, src.width
    nodata_val = src.nodata

# === Prepara i dati ===
n_bands, h, w = img.shape
X_img = img.reshape(n_bands, -1).T  # shape: (n_pixels, n_bands)
X_img = X_img[:, 768:]  # usa le stesse 768 feature usate per il training

# === Maschera nodata ===
if nodata_val is not None:
    mask_valid = ~np.any(X_img == nodata_val, axis=1)
else:
    mask_valid = ~np.isnan(X_img).any(axis=1)

X_valid = X_img[mask_valid]

# === Applica modello Isolation Forest ===
y_pred = np.full(X_img.shape[0], 0, dtype="float32")  # 0 = nodata / ignora
y_pred[mask_valid] = iso.decision_function(X_valid)  # -1 (outlier), 1 (inlier)

# === Ricostruisci immagine ===
outlier_map = y_pred.reshape(h, w).astype("float32")

# === Salva raster ===
profile.update({
    "count": 1,
    "dtype": "float32",
    "nodata": 0,
    "compress": "deflate"
})
output_path = "outlier_map_lesina_2025.tif"
with rasterio.open(output_path, "w", **profile) as dst:
    dst.write(outlier_map, 1)

print(f"✅ Raster outlier salvato: {output_path}")
print(f"⏱️ Tempo totale: {time() - t0:.2f} s")
