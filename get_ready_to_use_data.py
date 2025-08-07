import rasterio
from rasterio.features import rasterize
import geopandas as gpd
import pandas as pd
import numpy as np
from pathlib import Path

# === 1. Ingressi ===
vector_path = "/lustrehome/cilli/wadit/poligoni/20250714_foggia_lesina_data.shp"

# (anno, path_tiff)
input_files = [
    (2025, "full_embedding_lesina_2025.tif"),
    (2024, "full_embedding_lesina_2024.tif"),
    (2019, "full_embedding_lesina_2019.tif"),
    (2025, "full_embedding_foggia_2025.tif"),
    (2024, "full_embedding_foggia_2024.tif"),
    (2023, "full_embedding_foggia_2023.tif"),
    (2019, "full_embedding_foggia_2019.tif"),
]

# === 2. Carica shapefile una volta sola ===
gdf_all = gpd.read_file(vector_path)
gdf_all["id"] = gdf_all.index + 1  # evitiamo ID=0

# === 3. Loop per ciascun file ===
df_list = []

for anno, tiff_path in input_files:
    print(f"🔄 Elaborazione: {tiff_path} per l'anno {anno}")
    
    gdf = gdf_all[gdf_all["anno"] == anno].copy()
    if gdf.empty:
        print(f"⚠️ Nessun poligono per anno {anno}, salto...")
        continue
    
    # === Carica raster ===
    with rasterio.open(tiff_path) as src:
        img = src.read()  # (bands, H, W)
        transform = src.transform
        crs = src.crs
        height, width = src.height, src.width
        n_bands = src.count
        gdf = gdf.to_crs(crs)

    # === Rasterizza ===
    shapes = ((geom, fid) for geom, fid in zip(gdf.geometry, gdf["id"]))
    id_mask = rasterize(
        shapes=shapes,
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype="int32"
    )

    # === Estrai pixel validi ===
    valid_mask = id_mask > 0
    X = img[:, valid_mask].T  # shape: (n_pixels, n_bands)
    fid_pixels = id_mask[valid_mask]

    # === Crea dataframe pixel-wise ===
    feature_names = [f'band_{i+1}' for i in range(n_bands)]
    df_pixels = pd.DataFrame(X, columns=feature_names)
    df_pixels["id"] = fid_pixels

    # === Join con attributi ===
    df_attr = gdf.drop(columns="geometry")
    df_full = df_pixels.merge(df_attr, on="id", how="left")

    # === Aggiungi colonne extra (es: anno, nome file) ===
    df_full["anno"] = anno
    df_full["file"] = Path(tiff_path).name
    
    df_list.append(df_full)

# === 4. Concatena tutto ===
df_all = pd.concat(df_list, axis=0, ignore_index=True)
print("✅ DataFrame finale:", df_all.shape)
print(df_all.head())


df_all.to_csv("embedding_table.csv")

