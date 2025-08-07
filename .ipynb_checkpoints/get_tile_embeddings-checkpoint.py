import torch
from hubconf import AnySat


model = torch.hub.load('gastruc/anysat', 'anysat', pretrained=True, force_reload=True, flash_attn=False)
model = AnySat.from_pretrained('base', flash_attn=False)

# Normalize data. AnySat requires data to be normalized. ---  I will further use Aerial imagery (maybe)

MEAN_AERIAL = torch.tensor([
        150.89349365234375,
        92.7138900756836,
        84.85437774658203,
        80.70423889160156
    ]).float()
STD_AERIAL = torch.tensor([
        36.764923095703125,
        27.62498664855957,
        22.479450225830078,
        26.733688354492188
    ]).float()

MEAN_S2 = torch.tensor([
        4304.32958984375,
        4159.2666015625,
        4057.776611328125,
        4328.951171875,
        4571.22119140625,
        4644.87109375,
        4837.2470703125,
        4700.2578125,
        2823.264404296875,
        2319.97021484375
    ]).float()
STD_S2 = torch.tensor([
        3537.99755859375,
        3324.23486328125,
        3270.070068359375,
        3250.530029296875,
        2897.391357421875,
        2754.4970703125,
        2821.521484375,
        2625.952392578125,
        1731.56298828125,
        1549.3028564453125
    ]).float()


def generate_patches_with_overlap(tensor, patch_size=100, stride=100):
    """Genera patches con overlap controllato"""
    T, C, H, W = tensor.shape
    pad_h = (patch_size - H % stride) % stride
    pad_w = (patch_size - W % stride) % stride
    
    tensor = torch.nn.functional.pad(tensor, (0, pad_w, 0, pad_h), mode='reflect')
    
    patches = tensor.unfold(2, patch_size, stride).unfold(3, patch_size, stride)
    patches = patches.contiguous().view(T, C, -1, patch_size, patch_size)
    return patches.permute(2, 0, 1, 3, 4)

# Esempio con overlap 50%
patches = generate_patches_with_overlap(s2, patch_size=100, stride=100)




anni = [2019, 2023, 2025]

for anno in anni:
    input_dir = "/lustrehome/cilli/wadit/output_sentinel2/"
    output_dir = f"/lustrehome/cilli/wadit/AnySat/tensor_output/{anno}/"
    os.makedirs(output_dir, exist_ok=True)

    tif_files = sorted(glob.glob(os.path.join(input_dir, f"sentinel2_{anno}*.tif")))
    print(f"[{anno}] Trovati {len(tif_files)} file TIFF")

    dates = [extract_date_from_filename(f) for f in tif_files]
    doy = [d.timetuple().tm_yday for d in dates]

    with rasterio.open(tif_files[0]) as src:
        height, width = src.shape
        num_bands = src.count
        dtype = src.dtypes[0]
        crs = src.crs
        transform = src.transform

    num_timesteps = len(tif_files)
    tensor = np.empty((num_timesteps, num_bands, height, width), dtype=dtype)

    for i, tif_file in enumerate(tif_files):
        with rasterio.open(tif_file) as src:
            tensor[i] = src.read()
        print(f"[{anno}] Caricato: {os.path.basename(tif_file)}")

    #np.save(os.path.join(output_dir, "s2_tensor.npy"), tensor)
    #np.save(os.path.join(output_dir, "dates_doy.npy"), doy)

    # Conversione a torch e normalizzazione
    s2 = torch.from_numpy(tensor)
    s2_dates = torch.tensor(doy)
    s2 = (s2 - MEAN_S2[:, None, None]) / STD_S2[:, None, None]

    # Patching
    patches = generate_patches_with_overlap(s2, patch_size=100, stride=100)

    # Estrazione e salvataggio embedding
    embedding_dir = f"/lustrehome/cilli/wadit/AnySat/embeddings/foggia_{anno}/"
    os.makedirs(embedding_dir, exist_ok=True)

    for B in range(patches.shape[0]):
        s2_patches = patches[B:B+1]
        s2_dates_patches = s2_dates.unsqueeze(0)

        data = {"s2": s2_patches, "s2_dates": s2_dates_patches}

        t0 = time()
        features = model(data, patch_size=10, output='dense', output_modality="s2")
        t1 = time()
        print(f"[{anno}] Patch {B} - Tempo: {t1-t0:.2f}s - Shape: {features.shape}")

        features_np = features.squeeze(0).permute(2, 0, 1).cpu().detach().numpy()
        num_cols = (width + 100 - 1) // 100
        row, col = B // num_cols, B % num_cols
        x_offset, y_offset = col * 100, row * 100
        transform_patch = transform * Affine.translation(x_offset, y_offset)

        out_path = os.path.join(embedding_dir, f"patch_{B:03d}_features.tif")
        with rasterio.open(
            out_path,
            "w",
            driver="GTiff",
            height=100,
            width=100,
            count=features_np.shape[0],
            dtype=features_np.dtype,
            crs=crs,
            transform=transform_patch
        ) as dst:
            for i in range(features_np.shape[0]):
                dst.write(features_np[i], i + 1)

        print(f"✅ [{anno}] Salvato: {out_path}")
