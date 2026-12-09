# Classificacao de Objetos de Interesse via Sentinel-2

Pipeline de Machine Learning para detectar instalacoes fotovoltaicas (ou outros objetos de
interesse) usando imagens multitemporais Sentinel-2 e redes neurais densas (MLP).
Funciona em qualquer lugar do mundo — basta selecionar os tiles Sentinel-2 desejados.

**Baseado em:** Lozano-Tello et al. (2025), *Sustainability* 17, 8628
**DOI:** https://doi.org/10.3390/su17198628

---

## Sobre o artigo

O paper avalia duas abordagens para mapear instalacoes solares:
1. Segmentacao semantica em ortofotos de alta resolucao
2. **Classificacao multitemporal Sentinel-2** (esta implementacao)

A abordagem Sentinel-2 constroi uma imagem sintetica com **144 features por pixel**
(12 bandas espectrais x 12 pentadas de 5 dias em junho-julho), depois treina uma
rede neural densa (MLP) via Grid Search. No estudo original sobre Extremadura (Espanha),
o melhor modelo alcanca OA=98.22% e F1=97.95%.

Esta implementacao generaliza a metodologia para **qualquer tile do grid global Sentinel-2**,
com suporte a dois modos de amostragem: OSM (padrão) ou arquivo proprio de poligonos.

---

## Esquematico do pipeline

```
+----------------------------------+
| CONFIG: TILE_IDS, FONTE_POSITIVOS|
| BUFFER_M, USAR_GEE_RF, etc.      |
+----------------------------------+
            |
            v
+----------------------------------+
| AOI: grid global Sentinel-2      |
| filtrado por TILE_IDS            |
+----------------------------------+
            |
     +------+------+
     |             |
     v             v
+----------+  +-----------------------------+
| S2 L2A   |  | FONTE='osm':                |
| Jun-Jul  |  |   OSM Overpass (bbox tiles) |
| Cloud SCL|  |   power=plant+solar         |
| Gap-fill |  | FONTE='arquivo':            |
+----------+  |   gpd.read_file(arquivo)    |
     |        |   label=1 (pos), 0 (neg)    |
     |        +-----------------------------+
     |                    |
     v                    v
+----------+  +-----------------------------+
| 144 bands|  | FONTE='osm':                |
| stack    |  |   centroide+buffer BUFFER_M |
| (12x12)  |  |   CORINE negatives          |
+----------+  | FONTE='arquivo':            |
     |        |   poligonos inteiros        |
     |        |   sem CORINE               |
     |        +-----------------------------+
     |                    |
     +-> sampleRegions <--+
            |
            v
+----------------------------------+
| DataFrame: amostras + 144 bands  |
| Download por classe, batch=200   |
+----------------------------------+
            |
            v
+----------------------------------+
| Grid Search MLP                  |
| 7 arquiteturas x 3 batch x 3 lr  |
| = 63 combinacoes, 5-fold CV      |
+----------------------------------+
            |
            v
+----------------------------------+
| Melhor modelo salvo              |
| mlp_model.pkl + scaler.pkl       |
+----------------------------------+
            |
     +------+------+
     |             |
     v             v
+----------+  +-----------+
| GEE RF   |  | MLP local |
| opcional |  | infer_tile|
| na nuvem |  | .py       |
+----------+  +-----------+
```

---

## Resultados (Exemplo: T32UNA — Alemanha, jun-jul 2023)

| Metrica | Valor |
|---------|-------|
| Amostras totais | ~7 000 |
| Melhor arquitetura MLP | (128, 64), batch=32, lr=0.0005 |
| F1 cross-validation (5-fold) | 0.8989 |
| Overall Accuracy | **86.95%** |
| Cohen Kappa | 0.7228 |
| F1-Score (Positivo) | **0.8949** |
| AUC-ROC | 0.9415 |

> **Nota sobre a diferenca em relacao ao paper**: O paper original reporta OA=98.22%.
> A diferenca e esperada com rotulos OSM (menor qualidade que parcelas cadastrais SIGPAC).

---

## Estrutura do projeto

```
ModeloDeMLfotovoltaico/
├── solar_farm_classification.ipynb   # Notebook principal — rode na sequencia
├── infer_tile.py                     # Script de inferencia MLP em tile GeoTIFF
├── secrets.json                      # NAO commitado — contem o GEE project ID
├── .gitignore
└── README.md
```

Arquivos gerados ao rodar (nao commitados):
```
mlp_model.pkl              # Modelo MLP treinado (necessario para infer_tile.py)
scaler.pkl                 # StandardScaler (necessario para infer_tile.py)
samples_144bands.csv       # Amostras com 144 features
grid_search_results.csv    # Top 10 configuracoes do Grid Search
evaluation_results.png     # Matriz de confusao + ROC + curva de perda
temporal_profiles.png      # Perfis espectrais-temporais positivo vs negativo
```

---

## Pre-requisitos

### Python >= 3.9

### Pacotes
```bash
pip install earthengine-api folium osmnx geopandas scikit-learn seaborn shapely rasterio
```

### Google Earth Engine
Conta GEE ativa com um projeto habilitado. Autentique uma vez antes de rodar:
```bash
earthengine authenticate
```

### secrets.json
Crie o arquivo `secrets.json` na raiz do projeto:
```json
{
  "gee_project_id": "seu-projeto-gee"
}
```
**NUNCA commite este arquivo** (ja esta no `.gitignore`).

---

## Como rodar

### 1. Configurar os parametros

No inicio do notebook, edite o bloco CONFIG:

```python
# Tiles Sentinel-2 — IDs do grid global (ex: T32UNA = Alemanha central)
TILE_IDS = ['T32UNA']

# Fonte das amostras de treinamento
# 'osm'     → polígonos OSM power=plant+solar (requer CORINE para negativos)
# 'arquivo' → arquivo proprio com coluna label (1=pos, 0=neg), sem CORINE
FONTE_POSITIVOS = 'osm'

# [Apenas se FONTE='arquivo'] Caminho para o arquivo de poligonos
ARQUIVO_POLIGONOS = r'meus_poligonos.geojson'

# Area minima dos poligonos positivos (apenas se FONTE='osm')
AREA_MIN_HA = 10

# Usar TODAS as amostras do arquivo/OSM (True) ou somente de tiles especificos (False)?
TREINAMENTO_COM_TODAS_AMOSTRAS = True
TILES_TREINAMENTO = ['T32UNA']   # so usado se acima = False

# Raio do buffer centroide (apenas se FONTE='osm')
BUFFER_M = 150

# Amostras negativas por classe CORINE (apenas se FONTE='osm')
N_NEG_POR_CLASSE = 3000

# GEE Random Forest — inferencia na nuvem (False = usa infer_tile.py localmente)
USAR_GEE_RF = False

# Resolucao de amostragem para treinamento (metros)
SCALE_M = 10

# Resolucao do GeoTIFF exportado para inferencia local
# 20m reduz o arquivo de ~57 GB para ~3-6 GB (COG/DEFLATE)
EXPORT_SCALE_M = 20

# CRS para exportar tiles (EPSG:32632 = UTM 32N; ajuste para outros fusos)
CRS_EXPORT = 'EPSG:32632'
```

### 2. Executar as celulas na ordem

| Secao | O que faz | Tempo aprox. |
|-------|-----------|--------------|
| 0 | Instalacao de dependencias | 2-5 min |
| 1 | Imports + autenticacao GEE | < 1 min |
| 2 | AOI dos tiles selecionados | < 1 min |
| 3 | Stack Sentinel-2 (12 pentadas + gap-fill) | 2-5 min |
| 4 | Poligonos OSM ou carrega arquivo | 1-3 min |
| 5 | Amostras negativas CORINE (so se FONTE='osm') | 3-10 min |
| 6 | Amostras positivas | < 1 min (lazy) |
| 7 | Download DataFrame por batches | 15-40 min |
| 8-9 | Preparacao + Grid Search MLP | 30-90 min |
| 10 | Avaliacao + salvar mlp_model.pkl | < 2 min |
| 12 | GEE RF opcional (USAR_GEE_RF=True) | < 2 min |
| Export | Export tiles GeoTIFF por tile | Async no GEE |

### 3. Monitorar exports
Apos iniciar os exports:
https://code.earthengine.google.com/tasks

### 4. Inferencia local com MLP (infer_tile.py)
Apos o notebook gerar `mlp_model.pkl` e `scaler.pkl` (secao 10), e apos baixar o
tile GeoTIFF do Google Drive para a pasta do projeto:

```bash
python infer_tile.py
```

Ajuste `tile_path` no inicio do `infer_tile.py` para o tile baixado. O GEE pode dividir
tiles grandes em multiplos shards — o script aceita ambos os casos via glob:

```python
# Arquivo unico
tile_path = r'D:\tiles\T32UPU_144bands_filled.tif'

# Multiplos shards (GEE divide automaticamente acima de ~2 GB por arquivo)
tile_path = r'D:\tiles\T32UPU_144bands_filled*.tif'
```

O script faz mosaico automatico quando encontra multiplos arquivos e gera
`<nome>_predicted.tif` — abra no QGIS para visualizar pixels detectados (valor=1).
A area solar estimada e calculada a partir da resolucao real do arquivo (10m ou 20m).

---

## Decisoes tecnicas relevantes

**Grid global Sentinel-2 como AOI** — Substituicao da AOI fixa (pais) por tiles do
grid S2 (`projects/luciano-ufsc/assets/sentinel_2_tiling_grid_global`). O usuario seleciona
qualquer tile(s) do mundo. A query Overpass usa a bbox calculada dinamicamente dos tiles.

**FONTE='osm' vs 'arquivo'** — Quando o usuario fornece arquivo proprio com `label=1/0`,
CORINE e ignorado (negativos ja estao no arquivo), e os poligonos sao amostrados inteiros
(sem centroide+buffer, pois vetorizacao manual e mais precisa).

**Gap-fill com mediana sazonal** — Sem isso, qualquer pixel com nuvem em qualquer pentada
fica nulo nas 144 bandas. O gap-fill substitui pixels nulos pela mediana de jun-jul inteiro.
Essencial tanto para o treinamento quanto para o export do tile.

**Centroide + buffer 150m (FONTE='osm')** — Em vez de amostrar o poligono OSM inteiro,
o centroide recebe um buffer fixo. Isso garante pixels no interior da usina, longe das bordas
onde vegetacao pode contaminar poligonos mal desenhados, e evita `EEException: Computed value
is too large`.

**Download por classe em batches** — Baixar ~8 000 amostras x 144 bandas de uma vez estoura
limites. O download por classe em batches de 200 features mantem cada requisicao em ~230 KB.

**Resolucao separada para treino e export** — `SCALE_M=10` controla o `sampleRegions`
(qualidade das amostras de treinamento). `EXPORT_SCALE_M=20` controla o tile exportado para
`infer_tile.py`. Exportar a 20m reduz o arquivo de ~57 GB para ~3-6 GB (COG + DEFLATE interno).

**Export como Cloud Optimized GeoTIFF (COG)** — `formatOptions={'cloudOptimized': True}` ativa
COG com DEFLATE. COG e o unico parametro de formatOptions aceito pelo GEE para GeoTIFF — nao
ha parametro `compress` separado.

**Retry com backoff no Overpass** — A query OSM tenta cada servidor ate 3 vezes com espera
exponencial (0s, 5s, 15s) antes de tentar o proximo servidor. Necessario quando os servidores
Overpass estao sobrecarregados (erros 502).

**infer_tile.py aceita multiplos shards** — Para tiles grandes, o GEE divide o GeoTIFF em
arquivos de ~2 GB. O script detecta automaticamente via glob e faz mosaico com `rasterio.merge`
antes de classificar. A area solar e calculada pela resolucao real do arquivo.

**GEE RF opcional (USAR_GEE_RF=False por padrao)** — O GEE nao tem MLP nativo. O RF do GEE
tem desempenho similar (OA=86.61% vs 86.95% do MLP) e roda na nuvem. Por padrao desativado:
o usuario exporta o tile e roda `infer_tile.py` localmente com o MLP treinado.

---

## Referencia

Lozano-Tello, A.; Caballero-Mancera, A.; Luceno, J.; Clemente, P.J.
*Evaluating Two Approaches for Mapping Solar Installations to Support Sustainable Land Monitoring:
Semantic Segmentation on Orthophotos vs. Multitemporal Sentinel-2 Classification.*
Sustainability 2025, 17, 8628. https://doi.org/10.3390/su17198628
