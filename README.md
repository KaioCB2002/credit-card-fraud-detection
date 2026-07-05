# Detecção de Fraude em Cartões de Crédito 💳🕵️‍♂️

Este é um projeto simples de Machine Learning focado em identificar transações fraudulentas em cartões de crédito utilizando Regressão Logística. 

O projeto utiliza um dataset real (anonimizado) e lida com o desafio de classificação em um conjunto de dados altamente desbalanceado (onde as fraudes representam uma minoria muito pequena das transações).

## 🚀 Tecnologias Utilizadas
* **Python 3**
* **Pandas & NumPy:** Manipulação e análise de dados.
* **Scikit-Learn:** Pré-processamento, divisão de dados, criação do modelo de Regressão Logística e métricas de avaliação.

## 🧠 O que foi feito no código?
1. **Carregamento:** Ingestão de dados diretamente de um repositório na nuvem.
2. **Pré-processamento:** Aplicação de transformação logarítmica e padronização (StandardScaler) na variável de valor da transação (`Amount`).
3. **Divisão de Dados:** Separação entre treino e teste utilizando amostragem estratificada (`stratify=y`) para garantir a mesma proporção de fraudes em ambos os conjuntos.
4. **Modelagem:** Treinamento de um modelo `LogisticRegression`.
5. **Avaliação:** Geração de um relatório de classificação (Precision, Recall, F1-Score) para medir a eficácia do modelo.

## ⚙️ Como executar o projeto

1. Clone o repositório:
```bash
git clone [https://github.com/SEU-USUARIO/credit-card-fraud-detection.git](https://github.com/SEU-USUARIO/credit-card-fraud-detection.git)