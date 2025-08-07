import os
import datetime
from shapely.geometry import box, mapping
import geopandas as gpd
import numpy as np
import xarray as xr
from odc.stac import load
from pystac_client import Client
import rioxarray
import planetary_computer
from collections import defaultdict

# ==== PARAMETRI PRINCIPALI ====

time_range = "2019-01-01/2025-12-31"
output_dir = "../output_sentinel2"
crs_output = "EPSG:32632"
bands = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"] 
resolution = 10  # metri

# ==== CREA GEOMETRIA AOI ====
bbox = [15.23, 41.79, 15.46, 41.92] # lesina # foggia [15.46, 41.35, 15.74, 41.60] #  tutto [15.25460478, 41.36563106, 15.72351602, 41.91362861] #[15.2, 41.3, 15.6, 41.5]  # minx, miny, maxx, maxy (EPSG:4326)
aoi_geom = box(*bbox)

aoi_gdf = gpd.GeoDataFrame(geometry=[aoi_geom], crs="EPSG:4326")
aoi_geom_utm = aoi_gdf.to_crs(crs_output).geometry[0]

# ==== CONNETTI A CATALOGO ====
catalog = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")

# Ricerca elementi STAC
items = catalog.search(
    collections=["sentinel-2-l2a"],
    bbox=bbox,
    datetime=time_range,
    query={"eo:cloud_cover": {"lt": 20}},
    max_items=1000,
).item_collection()

print(f"Trovate {len(items)} immagini.")

# ==== FIRMA E RAGGRUPPA PER DATA ====
signed_items = [planetary_computer.sign(item) for item in items]

items_by_date = defaultdict(list)
for item in signed_items:
    dt = item.datetime.date()
    items_by_date[dt].append(item)

print(f"{len(items_by_date)} giorni unici con immagini trovati.")

# ==== CREA CARTELLA DI OUTPUT ====
os.makedirs(output_dir, exist_ok=True)

# ==== FUNZIONE DI MOSAICO, CLIP E SALVATAGGIO ====
for date, item_list in sorted(items_by_date.items()):
    print(f"\n🛰️ Elaborazione {date} con {len(item_list)} tile...")
    
    # Ordina per copertura nuvolosa (minore prima)
    item_list_sorted = sorted(
        item_list, 
        key=lambda item: item.properties.get('eo:cloud_cover', 100)
    )

    try:
        # Caricamento con mosaico automatico
        ds = load(
            items=item_list_sorted,
            bands=bands,
            bbox=bbox,
            crs=crs_output,
            resolution=resolution,
            resampling="nearest",
            chunks={},  # Usa Dask per gestione memoria
            groupby="solar_day",  # Raggruppa per giorno solare
            mosaic=True,          # Esegue mosaico sui gruppi
        ).astype(np.uint16)       # Converti in uint16

        # Se necessario, seleziona il primo timestamp (dovrebbe essere unico dopo il mosaico)
        if 'time' in ds.dims and ds.dims['time'] > 1:
            ds = ds.isel(time=0)
        elif 'time' in ds.dims:
            ds = ds.squeeze('time', drop=True)

        # Clip all'AOI
        ds = ds.rio.write_crs(crs_output)
        clipped = ds.rio.clip([mapping(aoi_geom_utm)])

        # Salva come GeoTIFF
        out_path = os.path.join(output_dir, f"sentinel2_{date}.tif")
        clipped.rio.to_raster(out_path, dtype=np.uint16)
        print(f"✅ Salvato: {out_path}")

    except Exception as e:
        print(f"❌ Errore durante l'elaborazione: {str(e)}")
        continue