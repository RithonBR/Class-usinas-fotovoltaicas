# Classificacao de Usinas Fotovoltaicas — Alemanha

Pipeline de Machine Learning para detectar usinas solares utility-scale na Alemanha usando
imagens multitemporais Sentinel-2 e redes neurais densas (MLP).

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

Esta implementacao adapta a metodologia para a **Alemanha** (~357 000 km2), usando
poligonos do OpenStreetMap no lugar de parcelas cadastrais.

---

## Esquematico do pipeline

```
+---------------------------+
|   AOI: Alemanha (FAO/GAUL)|
+---------------------------+
            |
            v
+---------------------------+       +---------------------------+
| Sentinel-2 L2A (GEE)     |       | OSM Overpass API          |
| Jun-Jul 2023, 549 cenas  |       | power=plant+solar >= 10ha |
| Cloud mask: SCL           |       | 492 poligonos, 109.66 km2 |
+---------------------------+       +---------------------------+
            |                                   |
            v                                   v
+---------------------------+       +---------------------------+
| 12 pentadas (5 dias cada) |       | CORINE Land Cover 2018    |
| Composite mediana         |       | Veg / Agua / Urbano / Bare|
| Gap-fill: mediana sazonal |       +---------------------------+
+---------------------------+                   |
            |                                   |
            v                                   v
+---------------------------+       +---------------------------+
| image_stack_filled        |       | Amostras negativas        |
| 144 bandas (12x12)        |       | por classe (CORINE pts)   |
| Sem pixels nulos          |       | -> sampleRegions          |
+---------------------------+       +---------------------------+
            |                                   |
            +-> centroide+buffer150m <----------+
            |   sampleRegions label=1  label=0
            v
+---------------------------+
| DataFrame: 7859 amostras  |
| Download por classe,      |
| batches de 200 features   |
+---------------------------+
            |
            v
+---------------------------+
| Grid Search MLP           |
| 7 arquiteturas x 3 batch  |
| x 3 lr = 63 combinacoes   |
| 5-fold CV, scoring='f1'   |
+---------------------------+
            |
            v
+---------------------------+
| Melhor modelo: (128,64)   |
| batch=32, lr=0.0005       |
| OA=86.95%, F1=0.8949      |
| AUC=0.9415                |
| Salvo: mlp_model.pkl      |
+---------------------------+
            |
     +------+------+
     |             |
     v             v
+-----------+ +-----------+
| GEE RF    | | MLP local |
| nacional  | | por tiles |
| (nativo)  | | infer_tile|
+-----------+ +-----------+
     |
     v
+---------------------------+
| Abertura morfologica      |
| (erosao + dilatacao)      |
+---------------------------+
     |
     v
+---------------------------+
| Export GeoTIFF 10m        |
| Export GeoJSON poligonos  |
| -> Google Drive           |
+---------------------------+
```

---

## Resultados (Alemanha, jun-jul 2023)

| Metrica | Valor |
|---------|-------|
| Amostras totais | 7 859 |
| Amostras solar (positivo) | 4 969 |
| Amostras nao-solar | 2 890 |
| Melhor arquitetura MLP | (128, 64), batch=32, lr=0.0005 |
| F1 cross-validation (5-fold) | 0.8989 |
| Overall Accuracy | **86.95%** |
| Cohen Kappa | 0.7228 |
| F1-Score Solar | **0.8949** |
| AUC-ROC | 0.9415 |
| RF baseline OA | 86.61% |

> **Nota sobre a diferenca em relacao ao paper**: O paper original reporta OA=98.22%.
> A diferenca e esperada: rotulos OSM tem menor qualidade que parcelas cadastrais validadas
> (SIGPAC), e a Alemanha tem ~8x mais area e maior diversidade de cobertura do solo.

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
mlp_model.pkl                  # Modelo MLP treinado (necessario para infer_tile.py)
scaler.pkl                     # StandardScaler (necessario para infer_tile.py)
samples_germany_144bands.csv   # 7859 amostras com 144 features
grid_search_results.csv        # Top 10 configuracoes do Grid Search
pentad_coverage.png            # Disponibilidade de cenas por pentada
evaluation_results.png         # Matriz de confusao + ROC + curva de perda
temporal_profiles.png          # Perfis espectrais-temporais solar vs nao-solar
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

Execute as celulas do notebook `solar_farm_classification.ipynb` **na ordem**.

### Tempo estimado por secao

| Secao | O que faz | Tempo aprox. |
|-------|-----------|--------------|
| 0 | Instalacao de dependencias | 2-5 min |
| 1 | Imports + autenticacao GEE | < 1 min |
| 2 | AOI Alemanha | < 1 min |
| 3 | Stack Sentinel-2 (12 pentadas + gap-fill) | 2-5 min |
| 4 | Download OSM via Overpass | 1-3 min |
| 5 | Amostras negativas CORINE | 3-10 min |
| 6 | Amostras positivas centroide+buffer 150m | < 1 min (lazy) |
| 7 | Download DataFrame por batches | 15-40 min |
| 8-9 | Preparacao + Grid Search MLP | 30-90 min |
| 10 | Avaliacao + salvar mlp_model.pkl | < 2 min |
| 11 | Comparacao RF | < 2 min |
| 12 | Classificacao GEE RF nacional | < 2 min (lazy) |
| 12.1 | Export tile para inferencia local | Inicia a task async |
| 13 | Visualizacao interativa | 2-5 min |
| 14 | Export para Drive (async) | Inicia a task; monitore no GEE |

### Monitorar exports
Apos a secao 14:
https://code.earthengine.google.com/tasks

### Inferencia local com MLP (infer_tile.py)
Apos o notebook gerar `mlp_model.pkl` e `scaler.pkl` (secao 10), e apos baixar o
tile `waldpolenz_tile_144bands_filled.tif` do Google Drive para a pasta do projeto:

```bash
python infer_tile.py
```

Vai gerar `waldpolenz_tile_144bands_filled_predicted.tif` — abra no QGIS para visualizar
os pixels detectados como solar (valor=1) sobre a area de Waldpolenz, Saxonia.

Para cobrir outras areas: ajuste `tile_path` no inicio do `infer_tile.py` para qualquer
tile exportado pela secao 12.1 do notebook.

---

## Decisoes tecnicas relevantes

**Gap-fill com mediana sazonal** — Sem isso, qualquer pixel com nuvem em qualquer pentada
fica nulo nas 144 bandas. O gap-fill substitui pixels nulos pela mediana de jun-jul inteiro.
Essencial tanto para o treinamento quanto para o export do tile (tiles exportados sem gap-fill
vem 100% NaN).

**Centroide + buffer 150m para amostras positivas** — Em vez de amostrar o polígono OSM inteiro,
o centroide de cada polígono recebe um buffer fixo de 150m (~70 pixels). Isso garante que os pixels
de treinamento estão no interior da usina, longe das bordas onde vegetação pode contaminar polígonos
mal desenhados. `sampleRegions` é seguro nessa escala: cada buffer tem ~70 pixels, muito abaixo do
limite que causaria `EEException: Computed value is too large`.

**Download por classe em batches** — Baixar a colecao mesclada de ~8 000 amostras x 144
bandas de uma vez tambem estoura limites. O download por classe (5 classes) em batches de
200 features mantem cada requisicao em ~230 KB.

**GEE RF para inferencia nacional** — O GEE nao tem MLP nativo. O `ee.Classifier.smileRandomForest`
tem desempenho similar (OA=86.61% vs 86.95% do MLP) e roda diretamente na nuvem.

**Tiles pequenos para inferencia MLP local** — Tiles grandes (Munich ~55km2) geram multiplos
arquivos GeoTIFF que requerem merge em memoria (~4GB RAM). Use tiles de ~5x5 km (Waldpolenz)
que cabem em 1 arquivo de ~200 MB.

---

## Referencia

Lozano-Tello, A.; Caballero-Mancera, A.; Luceno, J.; Clemente, P.J.
*Evaluating Two Approaches for Mapping Solar Installations to Support Sustainable Land Monitoring:
Semantic Segmentation on Orthophotos vs. Multitemporal Sentinel-2 Classification.*
Sustainability 2025, 17, 8628. https://doi.org/10.3390/su17198628
