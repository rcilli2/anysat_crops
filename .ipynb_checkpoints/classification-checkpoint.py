import pandas as pd 

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
import numpy as np

import rasterio
from rasterio.transform import Affine
from rasterio.enums import Resampling
from time import time

df_all = pd.read_csv("embedding_table.csv")


# Features (prime 64 bande)
X = df_all[[f'band_{i+1}' for i in range(768,1536)]].values

# Target: etichette da classificare (es. Tipologia o Classe)
y = df_all['Tipologia'].fillna('Unknown')  # oppure '0'

# Gruppi: id_parcella
groups = df_all['id']

# Codifica le etichette (se sono stringhe)
le = LabelEncoder()
y_encoded = le.fit_transform(y)


# KFold con raggruppamento per parcella (no leakage intra-parcella)
gkf = GroupKFold(n_splits=5)

# Classificatore LDA
lda = LDA()
model = LDA()
model.fit(X, y_encoded)
# Score medio (accuracy, puoi cambiare metrica)
scores = cross_val_score(lda, X, y_encoded, cv=gkf, groups=groups, scoring='accuracy')

print("Accuracy per fold:", scores)
print("Accuracy media: {:.2f}%".format(np.mean(scores) * 100))


t0 = time()
# === 1. Carica raster ===
raster_path = "full_embedding_lesina_2025.tif"
with rasterio.open(raster_path) as src:
    img = src.read()  # shape: (bands, height, width)
    transform = src.transform
    crs = src.crs
    profile = src.profile
    height, width = src.height, src.width

# === 2. Prepara dati per previsione ===
n_bands, h, w = img.shape
X = img.reshape(n_bands, -1).T  # shape: (n_pixels, n_bands)
X = X[:,768:]

# === 3. Opzionale: filtra nodata ===
mask_valid = ~np.any(X == src.nodata, axis=1)  # nodata mask
X_valid = X[mask_valid]

# === 4. Predizione LDA solo su pixel validi ===
y_pred = np.full(X.shape[0], -1)  # -1 = nodata di classificazione
y_pred[mask_valid] = model.predict(X_valid)

# === 5. Ricostruzione immagine classificata ===
classified = y_pred.reshape(h, w).astype("int16")  # usa int16 per supportare più classi

# === 6. Salva raster delle classi ===
profile.update({
    "count": 1,
    "dtype": "int16",
    "nodata": -1,
    "compress": "deflate"
})

output_path = "classified_lesina_2025.tif"
with rasterio.open(output_path, "w", **profile) as dst:
    dst.write(classified, 1)
t1 = time()

print("✅ Classificazione salvata:", output_path)
print(t1 - t0) 
