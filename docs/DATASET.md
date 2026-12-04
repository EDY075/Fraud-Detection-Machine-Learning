# Dataset — Credit Card Fraud Detection

## Origem

- **Dataset:** Credit Card Fraud Detection
- **Criadores:** Machine Learning Group (MLG) da Université Libre de Bruxelles (ULB),
  em colaboração com a **Worldline**.
- **Fonte canônica:** Kaggle — https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- **Espelho:** OpenML, `data_id=1597` — https://www.openml.org/d/1597
- **Licença:** **DbCL-1.0** (Open Data Commons Database Contents License, para o
  conteúdo do banco de dados) — https://opendatacommons.org/licenses/dbcl/1-0/
- **Citação pedida pelos criadores:**
  - Dal Pozzolo, Caelen, Johnson & Bontempi. *Calibrating Probability with
    Undersampling for Unbalanced Classification.* IEEE CIDM, 2015.
  - Dal Pozzolo, Caelen, Le Borgne, Waterschoot & Bontempi. *Learned lessons in
    credit card fraud detection from a practitioner perspective.* Expert Systems
    with Applications, 41(10), 4915–4928, 2014.

## Conteúdo

Transações de cartões de crédito de portadores europeus em **setembro de 2013
(2 dias)**. Por confidencialidade, as variáveis originais não são divulgadas:
`V1..V28` são componentes de PCA.

| Coluna | Descrição |
|---|---|
| `Time` | Segundos desde a 1ª transação do arquivo (0 a 172.792) |
| `V1`–`V28` | Componentes de PCA das variáveis originais (não divulgadas) |
| `Amount` | Valor da transação |
| `Class` | Alvo: `1` = fraude, `0` = legítima |

| Estatística | Valor |
|---|---|
| Linhas | 284.807 |
| Fraudes | 492 (0,172%) |
| Legítimas | 284.315 (99,828%) |
| Valores ausentes | 0 |
| Linhas exatamente duplicadas | 1.081 (removidas antes do split — ver abaixo) |
| Após deduplicação | 283.726 linhas, 473 fraudes (0,167%) |

## Como baixar (o dataset não é versionado aqui)

```bash
python scripts/download_data.py
```

O script tenta, nesta ordem: Kaggle API (`mlg-ulb/creditcardfraud`, requer
conta no Kaggle), OpenML (`data_id=1597`, download público) e um espelho no
Hugging Face (apenas fallback). O arquivo é verificado por tamanho
(150.828.752 bytes) e SHA-256.

Download manual: baixe `creditcard.csv` no Kaggle e salve como
`data/creditcard.csv` (a pasta `data/` está no `.gitignore`).

## Por que remover as duplicadas

O arquivo contém 1.081 linhas exatamente duplicadas. A mesma transação não
pode cair nos dois lados do split treino/teste (vazamento), por isso a
deduplicação é feita **antes** do split, no notebook e no script
(`notebook/train_baseline.py`). Os números do README e de `docs/results.md`
são os **após** a deduplicação.

## Limitações

- Dados de apenas 2 dias, de 2013, só de cartões europeus — padrões de fraude
  mudam com o tempo e nada aqui foi validado em dados mais recentes.
- `V1..V28` são PCA de variáveis não divulgadas: o modelo treinado aqui só
  pontua transações neste espaço de atributos, não transações brutas de outra
  fonte.
- Não usar para decisões reais de pagamento.
