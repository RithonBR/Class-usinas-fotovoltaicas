import rasterio
from rasterio.merge import merge
import numpy as np
import pickle
import glob
import os
import time

# Caminho para o tile baixado do Google Drive.
# Aceita 1 arquivo único OU um padrão glob quando o GEE dividiu em múltiplos shards.
# Exemplos:
#   tile_path = r'D:\tiles\T32UPU_144bands_filled.tif'               (arquivo único)
#   tile_path = r'D:\tiles\T32UPU_144bands_filled*.tif'              (múltiplos shards)
tile_path = r'd:\arquivos\ModeloDeMLfotovoltaico\T32UPU_144bands_filled*.tif'

with open('mlp_model.pkl', 'rb') as f:
    best_mlp = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
print('Modelos carregados.')

t0 = time.time()

tile_files = sorted(glob.glob(tile_path)) if '*' in tile_path else [tile_path]
if not tile_files:
    raise FileNotFoundError(f'Nenhum arquivo encontrado: {tile_path}')
print(f'Arquivos encontrados: {len(tile_files)}')


def infer_shard(path):
    """Classifica um shard e retorna o caminho do _predicted gerado."""
    with rasterio.open(path) as src:
        data     = src.read().astype(np.float32)
        profile  = src.profile.copy()
        pixel_m2 = abs(src.res[0] * src.res[1])
        print(f'  {os.path.basename(path)}: shape {data.shape}  ({data.nbytes/1e6:.0f} MB)')

    H, W = data.shape[1], data.shape[2]
    X = data.reshape(data.shape[0], -1).T

    valid = (~np.isnan(X).any(axis=1) & (X >= 0).all(axis=1) & (X <= 1).all(axis=1))
    X_sc  = scaler.transform(X[valid])
    y_pred = best_mlp.predict(X_sc)

    result = np.full(H * W, -1, dtype=np.int8)
    result[valid] = y_pred
    result_map = result.reshape(H, W)

    out = path.replace('.tif', '_predicted.tif')
    profile.update(count=1, dtype='int8', nodata=-1)
    with rasterio.open(out, 'w', **profile) as dst:
        dst.write(result_map[np.newaxis, :, :])

    solar_px = (result_map == 1).sum()
    print(f'    Solar: {solar_px} px  ({solar_px * pixel_m2 / 1e6:.4f} km2)')
    return out, solar_px, pixel_m2


if len(tile_files) == 1:
    out_path, solar_px, pixel_m2 = infer_shard(tile_files[0])
    area_km2 = solar_px * pixel_m2 / 1e6
    print(f'\nTotal solar: {solar_px} px  |  {area_km2:.4f} km2')
    print(f'Salvo em {out_path}  ({time.time()-t0:.1f}s)')
else:
    # Processa cada shard separadamente (evita OOM ao mesclar 144 bandas)
    pred_paths = []
    total_solar = 0
    pixel_m2_ref = None
    for i, f in enumerate(tile_files):
        print(f'Shard {i+1}/{len(tile_files)}:')
        out, solar_px, pixel_m2 = infer_shard(f)
        pred_paths.append(out)
        total_solar += solar_px
        pixel_m2_ref = pixel_m2

    # Mescla apenas as predições (1 banda int8 — tiny)
    print('\nMesclando predicoes...')
    srcs = [rasterio.open(p) for p in pred_paths]
    mosaic, transform = merge(srcs, nodata=-1)
    profile = srcs[0].profile.copy()
    profile.update(width=mosaic.shape[2], height=mosaic.shape[1], transform=transform)
    for s in srcs:
        s.close()

    # Nome de saida sem sufixos de shard
    base = os.path.basename(tile_files[0])
    shard_suffix = base[base.index('-'):]  # ex: '-0000000000-0000000000-002.tif'
    prefix = base[:base.index('-')]        # ex: 'T32UPU_144bands_filled'
    out_path = os.path.join(os.path.dirname(tile_files[0]), f'{prefix}_predicted.tif')

    with rasterio.open(out_path, 'w', **profile) as dst:
        dst.write(mosaic)

    # Remove arquivos de predicao intermediarios
    for p in pred_paths:
        os.remove(p)

    area_km2 = total_solar * pixel_m2_ref / 1e6
    print(f'Total solar: {total_solar} px  |  {area_km2:.4f} km2')
    print(f'Salvo em {out_path}  ({time.time()-t0:.1f}s)')

print('Abra no QGIS: valor 1 = solar, 0 = nao-solar, -1 = NoData')
