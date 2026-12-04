# Resultados — baseline de regressão logística

Reproduzível com `python notebook/train_baseline.py` ou com o notebook
`notebook/fraud_detection_baseline.ipynb`. Métricas completas em
`results/metrics.json`. Gerado em 2026-12-04, com scikit-learn 1.9.1.

## Configuração

- **Dataset:** Credit Card Fraud Detection (ULB/Worldline), após remover 1.081
  linhas duplicadas: **283.726 transações, 473 fraudes (0,167%)**.
- **Split:** estratificado 80/20, `random_state=42` — treino 226.980 (378 fraudes),
  teste **56.746 (95 fraudes)**.
- **Atributos:** `V1..V28` + `log1p(Amount)` padronizado (scaler ajustado só no
  treino). `Time` descartado.
- **Modelo:** `LogisticRegression(C=1.0, max_iter=1000)`.

## Resultados no teste (95 fraudes)

| Modelo | Limiar | Precision | Recall | F1 | PR-AUC | ROC-AUC | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline ingênuo (sempre "legítima") | — | 0,000 | 0,000 | 0,000 | — | — | 0 | 0 | 95 |
| Regressão logística ponderada (`class_weight='balanced'`) | 0,50 | 0,055 | 0,874 | 0,103 | 0,680 | 0,962 | 83 | 1.428 | 12 |
| Regressão logística ponderada | **0,99** (melhor F1) | **0,688** | **0,789** | **0,735** | 0,680 | 0,962 | 75 | 34 | 20 |
| Regressão logística ponderada | 0,95 (recall ≥ 0,80) | 0,433 | 0,811 | 0,564 | 0,680 | 0,962 | 77 | 101 | 18 |
| Regressão logística sem ponderação | 0,50 | 0,864 | 0,600 | 0,708 | 0,701 | 0,956 | 57 | 9 | 38 |

Os gráficos (curva Precision-Recall e Precision/Recall/F1 por limiar) estão
embutidos no notebook executado (`notebook/fraud_detection_baseline.ipynb`) e
são gerados localmente em `docs/assets/` ao rodar `notebook/train_baseline.py`
— as imagens não são versionadas.

## Leitura dos resultados

1. **Acurácia engana.** O baseline ingênuo acerta 99,83% do teste e não detecta
   nenhuma fraude (recall 0). Por isso o estudo usa precision, recall, F1 e
   PR-AUC — nunca acurácia isolada.
2. **O limiar é a decisão operacional.** Com `class_weight='balanced'` as
   probabilidades ficam infladas: em 0,50 o modelo detecta 83 das 95 fraudes,
   mas gera 1.428 falsos positivos; em 0,99, a precision sobe para 0,69 e o
   recall cai para 0,79 (75 fraudes detectadas, 34 falsos positivos).
   Não existe limiar "certo" sem o custo de revisar um alerta e o custo de
   deixar uma fraude passar.
3. **Sem ponderação, o modelo é conservador.** Em 0,50: precision 0,86 e recall
   0,60 — só 9 falsos positivos, mas 38 das 95 fraudes passam despercebidas.
4. **PR-AUC ~0,68–0,70** é o nível deste baseline linear: é o ponto de partida,
   não o estado da arte. Modelos baseados em árvores e técnicas de
   reamostragem são os próximos passos naturais (ver README).

## Limitações

- Dados de 2 dias em setembro de 2013, só cartões europeus; `V1..V28` são PCA
  de variáveis não divulgadas — o modelo não pontua transações fora deste
  dataset.
- Nenhuma validação em dados mais recentes; padrões de fraude mudam com o tempo.
- Não usar para decisões reais de pagamento.
