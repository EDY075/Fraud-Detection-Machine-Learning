![Fraud Detection — Machine Learning Study](docs/assets/fraud-detection-banner.png)

# Fraud Detection with Machine Learning

Estudo de detecção de fraudes em transações financeiras com foco em desbalanceamento de classes, preparação de atributos e avaliação orientada a recall e precision.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white) ![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=flat-square&logo=pandas) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) ![Status](https://img.shields.io/badge/Status-Notebook%20execut%C3%A1vel-16A34A?style=flat-square)

## Apresentação em vídeo

https://github.com/user-attachments/assets/ae4921f6-7e47-4b05-b0d2-447f776c3155

## Objetivo

O cenário documentado considera uma classe de fraude rara, próxima de 0,17% das transações. O objetivo é estudar como detectar o maior número possível de fraudes sem aceitar uma quantidade impraticável de falsos positivos.

## Resultados — baseline de regressão logística

Baseline executável em `notebook/fraud_detection_baseline.ipynb` (o mesmo
pipeline pode ser rodado por script: `python notebook/train_baseline.py`).
Teste: 56.746 transações, 95 fraudes. Detalhes em `docs/results.md` e
métricas completas em `results/metrics.json`.

| Modelo | Limiar | Precision | Recall | F1 | PR-AUC | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline ingênuo (sempre "legítima") | — | 0,000 | 0,000 | 0,000 | — | 0 | 0 | 95 |
| Regressão logística ponderada | 0,50 | 0,055 | 0,874 | 0,103 | 0,680 | 83 | 1.428 | 12 |
| Regressão logística ponderada | **0,99** (melhor F1) | **0,688** | **0,789** | **0,735** | 0,680 | 75 | 34 | 20 |
| Regressão logística sem ponderação | 0,50 | 0,864 | 0,600 | 0,708 | 0,701 | 57 | 9 | 38 |

Acurácia engana aqui: o baseline ingênuo acerta 99,83% e não detecta nenhuma
fraude. O limiar é a decisão operacional — em 0,50 o modelo ponderado detecta
87% das fraudes com 1.428 falsos positivos; em 0,99, a precision sobe para
0,69 e o recall cai para 0,79.

## Dataset

**Credit Card Fraud Detection** — Machine Learning Group (ULB), em colaboração
com a Worldline. Transações de cartões europeus em setembro de 2013 (2 dias):
284.807 transações, 492 fraudes (0,172%). Licença **DbCL-1.0**.
O dataset **não** é versionado neste repositório — veja `docs/DATASET.md`.

```bash
pip install -r requirements.txt
python scripts/download_data.py   # baixa e verifica data/creditcard.csv
```

## Como reproduzir

```bash
pip install -r requirements.txt
python scripts/download_data.py
python notebook/train_baseline.py          # gera results/metrics.json e os gráficos
# ou abra notebook/fraud_detection_baseline.ipynb no Jupyter e rode todas as células
```

## Abordagem

1. inspecionar distribuição, valores ausentes e possíveis vazamentos de alvo;
2. remover linhas exatamente duplicadas antes do split (a mesma transação não
   pode cair nos dois lados — 1.081 duplicadas removidas);
3. separar treino e teste com estratificação (80/20, `random_state=42`);
4. ajustar escalas e transformações somente a partir do treino;
5. criar um baseline com regressão logística (`class_weight='balanced'`),
   comparado com o baseline ingênuo e com a mesma regressão sem ponderação;
6. comparar precision, recall, F1, PR-AUC e matriz de confusão;
7. escolher o limiar de decisão conforme o custo operacional dos falsos
   negativos e falsos positivos.

## Estado atual

O notebook executável, o dataset referenciado e as métricas reproduzíveis já
foram publicados. Leia as [notas originais do projeto](docs/project-notes.md),
a [documentação do dataset](docs/DATASET.md) e o
[relatório de resultados](docs/results.md).

## Estrutura

```text
docs/
├── assets/
│   ├── fraud-detection-banner.png
│   ├── pr_curve.png
│   └── threshold_analysis.png
├── DATASET.md
├── project-notes.md
└── results.md
notebook/
├── fraud_detection_baseline.ipynb
└── train_baseline.py
results/
└── metrics.json
scripts/
└── download_data.py
data/                  # ignorado pelo .gitignore — baixe com scripts/download_data.py
requirements.txt
README.md
```

## Próximas entregas

- [x] notebook com pipeline reproduzível;
- [x] dataset público referenciado por origem e licença, sem redistribuição indevida;
- [x] comparação com baseline ingênuo;
- [x] curvas precision-recall e análise de limiar;
- [x] requirements ou ambiente reproduzível;
- [x] relatório de resultados e limitações.
- [ ] comparar com modelos baseados em árvores (ex.: Random Forest, Gradient Boosting);
- [ ] calibração de probabilidades e análise de custo por limiar;
- [ ] validação temporal (treinar no 1º dia, testar no 2º).

## Segurança dos dados

Datasets financeiros, credenciais, `.env`, modelos derivados de dados privados e informações pessoais não devem ser versionados. O repositório público inclui apenas documentação e artefatos próprios de apresentação. O dataset é baixado localmente para `data/` (ignorado pelo `.gitignore`) e nunca é enviado ao repositório.

## Licença

MIT — ver `LICENSE`.

## Autor

**Edmilson Gomes** — [GitHub @EDY075](https://github.com/EDY075)
