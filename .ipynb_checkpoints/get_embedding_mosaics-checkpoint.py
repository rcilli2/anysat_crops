from rasterio.merge import merge
import rasterio
import glob
import os

# Anni da processare
anni = [2025] #[2019, 2024, 2025]

for anno in anni:
    folder = f"/lustrehome/cilli/wadit/AnySat/embeddings/lesina_{anno}/"
    output_path = f"/lustrehome/cilli/wadit/AnySat/full_embedding_lesina_{anno}.tif"

    print(f"\n🔄 Inizio mosaicatura per l'anno {anno}...")

    # 1. Trova tutti i GeoTIFF delle patch
    tif_files = sorted(glob.glob(os.path.join(folder, "patch_*.tif")))

    if not tif_files:
        print(f"⚠️ Nessun file trovato per l'anno {anno} in {folder}")
        continue

    # 2. Apri tutti i dataset
    src_files_to_mosaic = [rasterio.open(fp) for fp in tif_files]

    # 3. Mosaicatura (può richiedere RAM elevata)
    mosaic, out_trans = merge(src_files_to_mosaic)

    # 4. Usa attributi del primo file
    out_meta = src_files_to_mosaic[0].meta.copy()
    out_meta.update({
        "height": mosaic.shape[1],
        "width": mosaic.shape[2],
        "transform": out_trans,
        #"compress": "LZW",  # o "DEFLATE"
        #"tiled": True       # migliora la gestione di file grandi
    })

    # 5. Salva mosaicatura
    with rasterio.open(output_path, "w", **out_meta) as dest:
        dest.write(mosaic)

    # Chiudi i file
    for src in src_files_to_mosaic:
        src.close()

    print(f"✅ Mosaicatura completata per il {anno}: {output_path}")
