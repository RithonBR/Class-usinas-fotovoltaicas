import rasterio
import numpy as np
import pickle
import time

# Ajuste este caminho para o tile baixado do Google Drive
tile_path = r'CAMINHO-SEU\tramm_tile_144bands_filled.tif'

with open('mlp_model.pkl', 'rb') as f:
    best_mlp = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
print('Modelos carregados.')

t0 = time.time()
with rasterio.open(tile_path) as src:
    data = src.read().astype(np.float32)  # (144, H, W)
    profile = src.profile.copy()
    print(f'Tile shape: {data.shape}  ({data.nbytes/1e6:.0f} MB)')

H, W = data.shape[1], data.shape[2]
X_tile = data.reshape(144, -1).T  # (H*W, 144)

valid = ~np.isnan(X_tile).any(axis=1) & (X_tile >= 0).all(axis=1) & (X_tile <= 1).all(axis=1)
X_valid = X_tile[valid]
print(f'Pixels validos: {valid.sum()} / {len(valid)} ({valid.mean()*100:.1f}%)')

X_scaled = scaler.transform(X_valid)
y_pred   = best_mlp.predict(X_scaled)

result = np.full(H * W, -1, dtype=np.int8)
result[valid] = y_pred
result_map = result.reshape(H, W)

solar_px = (result_map == 1).sum()
area_km2 = solar_px * 100 / 1e6
print(f'Pixels solar detectados: {solar_px}')
print(f'Area solar estimada    : {area_km2:.4f} km2')

out_path = tile_path.replace('.tif', '_predicted.tif')
profile.update(count=1, dtype='int8', nodata=-1)
with rasterio.open(out_path, 'w', **profile) as dst:
    dst.write(result_map[np.newaxis, :, :])

print(f'Salvo em {out_path}  ({time.time()-t0:.1f}s)')
print('Abra no QGIS: valor 1 = solar, 0 = nao-solar, -1 = NoData')
