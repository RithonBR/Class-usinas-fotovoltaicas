# Resultados — Classificação de Usinas Fotovoltaicas (T32UPU · Bavária, Alemanha)

> **Aviso sobre falsos positivos**
>
> Dependendo da composição das amostras de treinamento, o modelo pode confundir usinas solares com
> áreas urbanas e estradas, que compartilham características espectrais semelhantes (superfícies
> escuras, baixa reflectância no NIR). Isso **não é um problema grave**: utilizando a relação
> **perímetro / área** (índice de compacidade) é possível filtrar objetos alongados como estradas,
> que possuem razão muito alta em relação a usinas solares que tendem a ser compactas. Além disso,
> bases públicas de localização de áreas urbanas (ex: CORINE Land Cover, OpenStreetMap) permitem
> realizar diferenças espaciais e remover facilmente regiões edificadas. Com um pós-processamento
> simples esses casos são contornados sem comprometer a qualidade geral do mapeamento.

---

## Resultado 1

| Sentinel-2 RGB | Classificação MLP |
|:-:|:-:|
| ![RGB 1](Resultado1RGB.jfif) | ![Predito 1](Resultado1PREDITO.jpeg) |

---

## Resultado 2

| Sentinel-2 RGB | Classificação MLP |
|:-:|:-:|
| ![RGB 2](Resultado2RGB.jpeg) | ![Predito 2](Resultado2PREDITO.jpeg) |

---

## Resultado 3

| Sentinel-2 RGB | Classificação MLP |
|:-:|:-:|
| ![RGB 3](Resultado3RGB.jpeg) | ![Predito 3](Resultado3PREDITO.jpeg) |

---

## Resultado 4

| Sentinel-2 RGB | Classificação MLP |
|:-:|:-:|
| ![RGB 4](Resultado4RGB.jpeg) | ![Predito 4](Resultado4PREDITO.jpeg) |

---

## Métricas de inferência (tile T32UPU)

| Shard | Pixels solar | Área estimada |
|-------|-------------|---------------|
| 1/4 | 180 526 | 72,21 km² |
| 2/4 | 17 252 | 6,90 km² |
| 3/4 | 63 021 | 25,21 km² |
| 4/4 | 31 194 | 12,48 km² |
| **Total** | **291 993** | **~116,8 km²** |

## Métricas de treinamento (tile T32UNA · conjunto de validação)

| Métrica | Valor |
|---------|-------|
| Overall Accuracy (OA) | **86,95%** |
| Cohen Kappa | 0,7228 |
| F1-Score Solar | **0,8949** |
| F1-Score Não-Solar | 0,8278 |
| AUC-ROC | 0,9415 |
| Melhor arquitetura MLP | (128, 64) · batch=32 · lr=0,0005 |
