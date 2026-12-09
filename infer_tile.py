import rasterio
from rasterio.merge import merge
import numpy as np
import pickle
import glob
import time

# Caminho para o tile baixado do Google Drive.
# Aceita 1 arquivo único OU um padrão glob quando o GEE dividiu em múltiplos shards.
# Exemplos:
#   tile_path = r'D:\tiles\T32UPU_144bands_filled.tif'               (arquivo único)
#   tile_path = r'D:\tiles\T32UPU_144bands_filled-*.tif'             (múltiplos shards)
tile_path = r'CAMINHO-SEU\T32UPU_144bands_filled*.tif'

with open('mlp_model.pkl', 'rb') as f:
    best_mlp = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
print('Modelos carregados.')

t0 = time.time()

# Abre 1 ou múltiplos arquivos (shards do GEE)
tile_files = sorted(glob.glob(tile_path)) if '*' in tile_path else [tile_path]
if not tile_files:
    raise FileNotFoundError(f'Nenhum arquivo encontrado: {tile_path}')
print(f'Arquivos encontrados: {len(tile_files)}')

if len(tile_files) == 1:
    with rasterio.open(tile_files[0]) as src:
        data     = src.read().astype(np.float32)
        profile  = src.profile.copy()
        pixel_m2 = abs(src.res[0] * src.res[1])
        print(f'Tile shape: {data.shape}  ({data.nbytes/1e6:.0f} MB)  resolucao: {src.res[0]:.0f}m')
else:
    # Múltiplos shards — mosaico em memória
    srcs = [rasterio.open(f) for f in tile_files]
    data, transform = merge(srcs)
    data = data.astype(np.float32)
    profile  = srcs[0].profile.copy()
    pixel_m2 = abs(srcs[0].res[0] * srcs[0].res[1])
    profile.update(width=data.shape[2], height=data.shape[1], transform=transform)
    for s in srcs:
        s.close()
    print(f'Mosaico shape: {data.shape}  ({data.nbytes/1e6:.0f} MB)  resolucao: {srcs[0].res[0]:.0f}m')

H, W = data.shape[1], data.shape[2]
X_tile = data.reshape(data.shape[0], -1).T  # (H*W, bands)

valid = ~np.isnan(X_tile).any(axis=1) & (X_tile >= 0).all(axis=1) & (X_tile <= 1).all(axis=1)
X_valid = X_tile[valid]
print(f'Pixels validos: {valid.sum()} / {len(valid)} ({valid.mean()*100:.1f}%)')

X_scaled = scaler.transform(X_valid)
y_pred   = best_mlp.predict(X_scaled)

result = np.full(H * W, -1, dtype=np.int8)
result[valid] = y_pred
result_map = result.reshape(H, W)

solar_px = (result_map == 1).sum()
area_km2 = solar_px * pixel_m2 / 1e6
print(f'Pixels solar detectados: {solar_px}')
print(f'Area solar estimada    : {area_km2:.4f} km2')

out_path = tile_files[0].replace('.tif', '_predicted.tif').replace('-0000000000-0000000000', '')
profile.update(count=1, dtype='int8', nodata=-1)
with rasterio.open(out_path, 'w', **profile) as dst:
    dst.write(result_map[np.newaxis, :, :])

print(f'Salvo em {out_path}  ({time.time()-t0:.1f}s)')
print('Abra no QGIS: valor 1 = solar, 0 = nao-solar, -1 = NoData')
