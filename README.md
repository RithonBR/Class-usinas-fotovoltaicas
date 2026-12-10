# Classificação de Usinas Fotovoltaicas via Sentinel-2

Pipeline de Machine Learning para detectar instalações fotovoltaicas (ou outros objetos de
interesse) usando imagens multitemporais Sentinel-2 e redes neurais densas (MLP).
Funciona em qualquer lugar do mundo — basta selecionar os tiles Sentinel-2 desejados.

**Baseado em:** Lozano-Tello et al. (2025), *Sustainability* 17, 8628
**DOI:** https://doi.org/10.3390/su17198628

---

## Resultados — Tile T32UPU (Bavária, Alemanha · jun-jul 2023)

> **Aviso sobre falsos positivos**
>
> Dependendo da composição das amostras de treinamento, o modelo pode confundir usinas solares com
> áreas urbanas e estradas, que compartilham características espectrais semelhantes (superfícies
> escuras, baixa reflectância no NIR). Isso **não é um problema grave**: utilizando a relação
> **perímetro / área** (índice de compacidade) é possível filtrar objetos alongados como estradas,
> que possuem razão muito alta em relação a usinas solares, que tendem a ser compactas. Além disso,
> bases públicas de localização de áreas urbanas (ex: CORINE Land Cover, OpenStreetMap) permitem
> realizar diferenças espaciais e remover facilmente regiões edificadas. Com um pós-processamento
> simples esses casos são contornados sem comprometer a qualidade geral do mapeamento.

### Resultado 1

| Basemap Google | Classificação MLP |
|:-:|:-:|
| ![Basemap 1](resultados/Resultado1RGB.jfif) | ![Predito 1](resultados/Resultado1PREDITO.jpeg) |

### Resultado 2

| Basemap Google | Classificação MLP |
|:-:|:-:|
| ![Basemap 2](resultados/Resultado2RGB.jpeg) | ![Predito 2](resultados/Resultado2PREDITO.jpeg) |

### Resultado 3

| Basemap Google | Classificação MLP |
|:-:|:-:|
| ![Basemap 3](resultados/Resultado3RGB.jpeg) | ![Predito 3](resultados/Resultado3PREDITO.jpeg) |

### Resultado 4

| Basemap Google | Classificação MLP |
|:-:|:-:|
| ![Basemap 4](resultados/Resultado4RGB.jpeg) | ![Predito 4](resultados/Resultado4PREDITO.jpeg) |

### Métricas de inferência (T32UPU)

| Shard | Pixels solar | Área estimada |
|-------|-------------|---------------|
| 1/4 | 180 526 | 72,21 km² |
| 2/4 | 17 252 | 6,90 km² |
| 3/4 | 63 021 | 25,21 km² |
| 4/4 | 31 194 | 12,48 km² |
| **Total** | **291 993** | **~116,8 km²** |

### Métricas de treinamento (T32UNA · conjunto de validação)

| Métrica | Valor |
|---------|-------|
| Overall Accuracy (OA) | **86,95%** |
| Cohen Kappa | 0,7228 |
| F1-Score Solar | **0,8949** |
| F1-Score Não-Solar | 0,8278 |
| AUC-ROC | 0,9415 |
| Melhor arquitetura MLP | (128, 64) · batch=32 · lr=0,0005 |

> **Nota sobre a diferença em relação ao paper**: O paper original reporta OA=98,22% (Extremadura,
> Espanha, com parcelas cadastrais SIGPAC). A diferença é esperada com rótulos OSM, que possuem
> menor precisão geométrica que dados cadastrais oficiais.

---

## Como funciona

O paper avalia duas abordagens para mapear instalações solares:
1. Segmentação semântica em ortofotos de alta resolução
2. **Classificação multitemporal Sentinel-2** (esta implementação)

A abordagem Sentinel-2 constrói uma imagem sintética com **144 features por pixel**
(12 bandas espectrais × 12 pêntadas de 5 dias em junho-julho), depois treina uma
rede neural densa (MLP) via Grid Search. O pipeline generaliza a metodologia para
**qualquer tile do grid global Sentinel-2**, com suporte a OSM ou arquivo próprio de polígonos.

```
┌─────────────────────────────────────────────────────────────────┐
│  CONFIG                                                         │
│  TILE_IDS · FONTE_POSITIVOS · SCALE_M · EXPORT_SCALE_M         │
│  USAR_GEE_RF · CRS_EXPORT · AREA_MIN_HA · N_NEG_POR_CLASSE     │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  AOI — Grid Global Sentinel-2                                   │
│  asset: sentinel_2_tiling_grid_global                           │
│  filtra por TILE_IDS → dissolve → bbox lat/lon                  │
└──────────────┬──────────────────────────┬───────────────────────┘
               │                          │
               ▼                          ▼
┌──────────────────────────┐  ┌───────────────────────────────────┐
│  Sentinel-2 L2A          │  │  Amostras de Treinamento          │
│                          │  │                                   │
│  Jun–Jul · 12 pêntadas   │  │  FONTE = 'osm'                    │
│  Cloud mask via SCL      │  │  ├─ OSM Overpass (power=plant     │
│  Resample → 10m bilinear │  │  │    + plant:source=solar)       │
│  Gap-fill mediana sazonal│  │  │  retry backoff: 3x por server  │
│                          │  │  ├─ Positivos: centroide          │
│  12 bandas × 12 pêntadas │  │  │    + buffer 150m              │
│  = 144 features/pixel    │  │  └─ Negativos: CORINE LC 2018    │
│                          │  │       veg / água / urbano / solo  │
│  ee.Algorithms.If para   │  │                                   │
│  pêntadas vazias         │  │  FONTE = 'arquivo'                │
└──────────┬───────────────┘  │  ├─ Polígonos label=1 (pos)      │
           │                  │  ├─ Polígonos label=0 (neg)      │
           │                  │  └─ CORINE não utilizado          │
           │                  └──────────────┬────────────────────┘
           │                                 │
           └────────────┬────────────────────┘
                        │  sampleRegions (SCALE_M=10m)
                        ▼  batch=200 por classe
┌─────────────────────────────────────────────────────────────────┐
│  DataFrame — ~8 000 amostras × 144 features                     │
│  StandardScaler · train/val split 70/30 · stratify             │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  Grid Search MLP — 63 combinações · 5-fold CV                   │
│                                                                 │
│  Arquiteturas : (64,32) (128,64) (16,8) (32,16)                 │
│                 (64,32,16) (32,16,8) (128,64,32)                │
│  Batch size   : 32 · 64 · 128                                   │
│  Learning rate: 0.0001 · 0.0005 · 0.001                        │
│  Ativação: ReLU · Solver: Adam · Early stopping                 │
└───────────────────────────┬─────────────────────────────────────┘
                            │  melhor modelo
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  mlp_model.pkl  +  scaler.pkl                                   │
│  OA=86.95% · Kappa=0.72 · F1=0.89 · AUC=0.94 (T32UNA)         │
└──────────────┬──────────────────────────┬───────────────────────┘
               │                          │
               ▼                          ▼
┌──────────────────────────┐  ┌───────────────────────────────────┐
│  GEE RF (opcional)       │  │  Export → Google Drive            │
│  USAR_GEE_RF = True      │  │  EXPORT_SCALE_M = 20m             │
│                          │  │  COG + DEFLATE (~3-6 GB/tile)     │
│  smileRandomForest       │  │  ~7h por tile no GEE batch        │
│  200 árvores             │  │             │                     │
│  classifica na nuvem     │  │             ▼                     │
│  sem download            │  │  infer_tile.py (MLP local)        │
│                          │  │  shards → inferência → mosaic     │
│                          │  │  _predicted.tif (1 banda int8)    │
│                          │  │  valor 1=solar · 0=não-solar      │
└──────────────────────────┘  └───────────────────────────────────┘
```

| Processamento GEE | Arquivo GB RAW | Resultado Processado MLP |
|:-:|:-:|:-:|
| ![Processamento GEE](resultados/ProcessamentoGEE.png) | ![Arquivo RAW](resultados/Arquivos%20GB%20RAW.png) | ![Resultado ML](resultados/Resultados%20RAW%20Processado%20ML.png) |

---

## Pre-requisitos

### Python >= 3.9

```bash
pip install earthengine-api folium osmnx geopandas scikit-learn seaborn shapely rasterio
```

### Google Earth Engine

Conta GEE ativa com um projeto habilitado. Autentique uma vez antes de rodar:
```bash
earthengine authenticate
```

### secrets.json

Crie na raiz do projeto — **nunca commite este arquivo**:
```json
{
  "gee_project_id": "seu-projeto-gee"
}
```

---

## Como rodar

### 1. Configurar os parâmetros (bloco CONFIG do notebook)

```python
TILE_IDS        = ['T32UPU']   # tiles do grid global Sentinel-2
FONTE_POSITIVOS = 'osm'        # 'osm' ou 'arquivo'
AREA_MIN_HA     = 10           # area minima dos poligonos positivos (so FONTE='osm')
USAR_GEE_RF     = False        # True = classifica na nuvem; False = usa infer_tile.py
SCALE_M         = 10           # resolucao de amostragem para treinamento
EXPORT_SCALE_M  = 20           # resolucao do tile exportado (~3-6 GB com COG/DEFLATE)
CRS_EXPORT      = 'EPSG:32632' # UTM 32N; ajuste para o fuso dos seus tiles
```

### 2. Executar as células na ordem

| Seção | O que faz | Tempo aprox. |
|-------|-----------|--------------|
| 0 | Instalação de dependências | 2–5 min |
| 1 | Imports + autenticação GEE | < 1 min |
| 2 | AOI dos tiles selecionados | < 1 min |
| 3 | Stack Sentinel-2 (12 pêntadas + gap-fill) | 2–5 min |
| 4 | Polígonos OSM ou carrega arquivo | 1–3 min |
| 5 | Amostras negativas CORINE (só se FONTE='osm') | 3–10 min |
| 6 | Amostras positivas | < 1 min (lazy) |
| 7 | Download DataFrame por batches | 15–40 min |
| 8–9 | Grid Search MLP | 30–90 min |
| 10 | Avaliação + salvar mlp_model.pkl | < 2 min |
| Export | Export tiles GeoTIFF → Google Drive | Async no GEE (~7h por tile) |

Monitore exports em: https://code.earthengine.google.com/tasks

### 3. Inferência local com infer_tile.py

Após baixar o tile do Google Drive e ter `mlp_model.pkl` + `scaler.pkl`:

```python
# infer_tile.py — ajuste tile_path:

# Arquivo único
tile_path = r'D:\tiles\T32UPU_144bands_filled.tif'

# Múltiplos shards (GEE divide automaticamente acima de ~2 GB)
tile_path = r'D:\tiles\T32UPU_144bands_filled*.tif'
```

```bash
python infer_tile.py
```

Gera `_predicted.tif` — abra no QGIS (`valor 1 = solar`, `0 = não-solar`, `-1 = NoData`).
O script processa cada shard separadamente (evita falta de memória) e mescla apenas as
predições no final (~30 MB, 1 banda int8).

---

## Estrutura do projeto

```
ModeloDeMLfotovoltaico/
├── solar_farm_classification.ipynb   # Notebook principal
├── infer_tile.py                     # Inferencia MLP em tile GeoTIFF
├── resultados/                       # Imagens RGB + preditos
├── secrets.json                      # NAO commitado — GEE project ID
├── .gitignore
└── README.md
```

Arquivos gerados ao rodar (não commitados):
```
mlp_model.pkl              # Modelo MLP treinado
scaler.pkl                 # StandardScaler
samples_144bands.csv       # Amostras com 144 features
grid_search_results.csv    # Top 10 configuracoes do Grid Search
evaluation_results.png     # Matriz de confusao + ROC + curva de perda
temporal_profiles.png      # Perfis espectrais-temporais solar vs nao-solar
```

---

## Decisões técnicas relevantes

**Resolução separada para treino e export** — `SCALE_M=10` para sampleRegions (qualidade das
amostras). `EXPORT_SCALE_M=20` para o tile exportado, reduzindo de ~57 GB para ~3-6 GB (COG + DEFLATE).

**Gap-fill com mediana sazonal** — Sem isso, qualquer pixel com nuvem em qualquer pêntada
fica nulo nas 144 bandas. O gap-fill substitui pixels nulos pela mediana de jun-jul inteiro.

**Retry com backoff no Overpass** — Cada servidor Overpass é tentado até 3 vezes (0s, 5s, 15s)
antes de passar ao próximo. Necessário quando os servidores estão sobrecarregados (erros 502).

**Centroide + buffer 150m (FONTE='osm')** — Garante pixels no interior da usina, longe das bordas
onde vegetação pode contaminar polígonos mal desenhados pelo OSM.

**Download por classe em batches** — Baixar ~8 000 amostras × 144 bandas de uma vez estoura
limites do GEE. Download por classe em batches de 200 mantém cada requisição em ~230 KB.

**infer_tile.py processa shards individualmente** — Para tiles grandes o GEE divide o GeoTIFF em
arquivos de ~2 GB. O script classifica cada shard separadamente (evita OOM) e mescla apenas as
predições int8 no final.

---

## Referência

Lozano-Tello, A.; Caballero-Mancera, A.; Luceno, J.; Clemente, P.J.
*Evaluating Two Approaches for Mapping Solar Installations to Support Sustainable Land Monitoring:
Semantic Segmentation on Orthophotos vs. Multitemporal Sentinel-2 Classification.*
Sustainability 2025, 17, 8628. https://doi.org/10.3390/su17198628
