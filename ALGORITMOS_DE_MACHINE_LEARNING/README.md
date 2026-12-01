# Módulo 03 — Algoritmos de Machine Learning

> 💡 **Objetivo:** Dominar os algoritmos de aprendizado de máquina mais importantes da ciência de dados, entendendo a matemática subjacente, as premissas teóricas e a implementação prática em Python.

Bem-vindo ao módulo de **Algoritmos de Machine Learning**! Este repositório foi construído de forma estruturada e didática para proporcionar um entendimento profundo, prático e intuitivo dos principais algoritmos da ciência de dados.

Cada aula contém:
- 📑 Os **slides originais em PDF** do curso.
- 📘 Um **resumo teórico aprofundado (`aula_XX_resumo.md`)** explicando fórmulas, premissas, intuições geométricas e aplicações reais.
- 🐍 Um **script prático em Python (`aula_XX_exemplo.py`)**, fartamente comentado e pronto para execução.
- 📓 Os **notebooks interativos de referência (`.ipynb`)** e conjuntos de dados originais.

---

## 🗺️ Mapa de Aulas e Algoritmos

| Aula | Tópico Principal | Tipo de Aprendizado | Foco Teórico | Script Prático |
| :---: | :--- | :---: | :--- | :--- |
| **[Aula 01](AULA_01/)** | **Regressão Linear & Correlação** | Supervisionado (Regressão) | Coeficiente de Pearson, OLS (Mínimos Quadrados), $R^2$, Diagnóstico de Resíduos. | `aula_01_exemplo.py` |
| **[Aula 02](AULA_02/)** | **Naive Bayes** | Supervisionado (Classificação) | Teorema de Bayes, Priori/Posteriori, Suavização de Laplace, GaussianNB. | `aula_02_exemplo.py` |
| **[Aula 03](AULA_03/)** | **Redes Bayesianas** | Modelos Gráficos Probabilísticos | DAGs, CPTs, Fatoração Conjunta, d-Separação, Explaining Away. | `aula_03_exemplo.py` |
| **[Aula 04](AULA_04/)** | **Árvores de Decisão** | Supervisionado (Classif./Regressão) | Entropia de Shannon, Ganho de Informação, Impureza de Gini, Poda (Pruning). | `aula_04_exemplo.py` |
| **[Aula 05](AULA_05/)** | **Random Forest & Ensembles** | Supervisionado (Ensemble) | Sabedoria das Massas, Bagging, Subamostragem de Atributos, OOB Error, MDI. | `aula_05_exemplo.py` |
| **[Aula 06](AULA_06/)** | **KNN (K-Nearest Neighbors)** | Baseado em Instância (Lazy) | Distâncias Euclidiana/Manhattan, Padronização (Scaler), Maldição da Dimensionalidade. | `aula_06_exemplo.py` |
| **[Aula 07](AULA_07/)** | **K-Means Clustering** | Não Supervisionado (Agrupamento) | Centróides, Inércia (WCSS), Inicialização K-Means++, Método do Cotovelo e Silhueta. | `aula_07_exemplo.py` |
| **[Aula 08](AULA_08/)** | **Apriori & Regras de Associação** | Mineração de Dados (Associação) | Market Basket Analysis, Princípio da Antimonotonia, Suporte, Confiança e Lift. | `aula_08_exemplo.py` |

---

## 🌟 Script Master Consolidado

Deseja ver todos os 8 algoritmos em ação em uma única execução contínua?

Execute o script:
```bash
python ALGORITMOS_DE_MACHINE_LEARNING/algoritmos_ml_consolidado.py
```

---

## 🛠️ Como Executar os Códigos

Certifique-se de ter as dependências instaladas:
```bash
pip install -r requirements.txt
```

Para rodar qualquer uma das aulas individualmente:
```bash
python ALGORITMOS_DE_MACHINE_LEARNING/AULA_01/aula_01_exemplo.py
python ALGORITMOS_DE_MACHINE_LEARNING/AULA_02/aula_02_exemplo.py
# ... e assim por diante para todas as aulas!
```
