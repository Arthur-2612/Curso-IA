# Repositório de Estudos — Curso de Inteligência Artificial & Machine Learning

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?logo=scikit-learn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Conclu%C3%ADdo-brightgreen)
![Commits](https://img.shields.io/badge/Conventional-Commits-orange)

Este repositório reúne os conteúdos, materiais de apoio, resumos teóricos aprofundados, implementações práticas em Python e notebooks interativos desenvolvidos durante o curso de **Inteligência Artificial e Machine Learning**.

---

## 📌 Acesso Rápido
- 📘 [Módulo 1: Fundamentos de Machine Learning](MACHINE_LEARNING/).
- 🤖 [Módulo 2: Algoritmos de Machine Learning](ALGORITMOS_DE_MACHINE_LEARNING/).
- 🧠 [Módulo 3: Tópicos Avançados de Machine Learning](TOPICOS_AVANCADOS_DE_MACHINE_LEARNING/).
- 🚀 [Script Master Consolidado — Algoritmos](ALGORITMOS_DE_MACHINE_LEARNING/algoritmos_ml_consolidado.py).
- 🌟 [Script Master Consolidado — Tópicos Avançados](TOPICOS_AVANCADOS_DE_MACHINE_LEARNING/topicos_avancados_ml_consolidado.py).
- ⚙️ [Instalação e Dependências](#-instalação-e-ambiente-virtual).

O projeto é estruturado em módulos progressivos, garantindo tanto a compreensão matemática conceitual quanto a aplicação prática no código.

---

## 🗂️ Estrutura do Repositório

```text
Curso-IA/
│
├── MACHINE_LEARNING/                       # Módulo 1: Fundamentos de Machine Learning
│   ├── AULA_01/ (Introdução e Paradigmas)
│   ├── AULA_02/ (Definições e Tipos de Aprendizado)
│   ├── AULA_03/ (Conceitos, Overfitting e Underfitting)
│   ├── AULA_04/ (Classificação, Regressão, Matriz de Confusão, Scaling e Encoders)
│   ├── AULA_05/ (Agrupamentos e Clustering)
│   └── AULA_06/ (Regras de Associação)
│
├── ALGORITMOS_DE_MACHINE_LEARNING/          # Módulo 2: Algoritmos Clássicos de Machine Learning
│   ├── README.md                            # Guia específico do módulo
│   ├── algoritmos_ml_consolidado.py         # Script master unificando todos os 8 algoritmos
│   ├── AULA_01/ (Regressão Linear & Correlação de Pearson)
│   ├── AULA_02/ (Teorema de Bayes & Classificador Naive Bayes)
│   ├── AULA_03/ (Redes Bayesianas & Grafos Acíclicos Direcionados)
│   ├── AULA_04/ (Árvores de Decisão & Entropia / Gini)
│   ├── AULA_05/ (Random Forest & Ensemble Learning)
│   ├── AULA_06/ (K-Nearest Neighbors - KNN & Padronização)
│   ├── AULA_07/ (K-Means Clustering & Cotovelo / Silhueta)
│   └── AULA_08/ (Algoritmo Apriori & Regras de Associação)
│
├── TOPICOS_AVANCADOS_DE_MACHINE_LEARNING/   # Módulo 3: Tópicos Avançados de Machine Learning
│   ├── README.md                            # Guia específico do módulo
│   ├── topicos_avancados_ml_consolidado.py  # Script master unificando os 8 tópicos avançados
│   ├── AULA_01/ (Engenharia de Atributos, PCA & Seleção de Atributos)
│   ├── AULA_02/ (Variabilidade de Modelos & Intervalos de Confiança)
│   ├── AULA_03/ (Avaliação de Desempenho & Teste de Hipótese Z)
│   ├── AULA_04/ (Matriz de Custo & Classificação Sensível ao Custo)
│   ├── AULA_05/ (Técnicas Avançadas de Clusters: Hopkins, VAT, Dunn)
│   ├── AULA_06/ (Classificação Multilabel & Métricas: Exact Match, Hamming Loss)
│   ├── AULA_07/ (Datasets Desbalanceados: Undersampling, Oversampling & SMOTE)
│   └── AULA_08/ (AutoML, Tuning de Hiperparâmetros & Multi-Fidelity)
│
├── requirements.txt                         # Dependências do projeto (scikit-learn, pandas, numpy, scipy)
└── .gitignore                               # Configuração de arquivos ignorados no controle de versão
```

---

## 🚀 Módulo: Algoritmos de Machine Learning

Cada uma das 8 aulas deste módulo conta com:
1. **Slides Originais (.pdf):** Material oficial fornecido pelo curso.
2. **Resumo Teórico (.md):** Material pedagógico e minucioso, explicando deduções matemáticas, intuição geométrica, premissas e interpretações para o mundo real.
3. **Exemplo Prático (.py):** Código Python autônomo, limpo e didaticamente comentado.
4. **Notebooks Interativos (.ipynb) & Datasets:** Bases reais como `insurance.csv`, `mt_cars.csv` e `Transacoes.txt`.

### 🌟 Script Master Consolidado
Para executar uma demonstração completa que percorre todos os 8 algoritmos de forma contínua:
```bash
python ALGORITMOS_DE_MACHINE_LEARNING/algoritmos_ml_consolidado.py
```

---

## 🧠 Módulo: Tópicos Avançados de Machine Learning

Assim como os módulos anteriores, cada uma das 8 aulas de **Tópicos Avançados** reúne:
1. **Slides Originais (.pdf):** Material completo de Engenharia de Atributos, PCA, Intervalos de Confiança, Teste de Hipótese, Matriz de Custo, Validação de Clusters, Multilabel, Desbalanceamento e AutoML.
2. **Resumo Teórico (.md):** Explicação detalhada das fórmulas, critérios estatísticos e decisões de negócio.
3. **Exemplo Prático (.py):** Scripts autônomos e reproduzíveis em Python aplicando cada conceito em bases reais (`credit_simple.csv`, `Musica.csv`, `insurance.csv`, `Churn_treino.csv`).
4. **Notebooks Interativos (.ipynb) & Módulos Auxiliares:** Inclui `hopkins.py`, `metric.py`, `visual_assessment_of_tendency.py` e notebooks de AutoML/H2O.

### 🌟 Script Master Consolidado (Tópicos Avançados)
```bash
python TOPICOS_AVANCADOS_DE_MACHINE_LEARNING/topicos_avancados_ml_consolidado.py
```

---

## 💻 Instalação e Ambiente Virtual

Recomenda-se o uso de um ambiente virtual Python (3.10+):

```bash
# 1. Clonar o repositório
git clone https://github.com/usuario/Curso-IA.git
cd Curso-IA

# 2. Criar e ativar o ambiente virtual
python -m venv venv
# No Windows:
venv\Scripts\activate
# No Linux/Mac:
source venv/bin/activate

# 3. Instalar as dependências necessárias
pip install -r requirements.txt
```

---

## 🏷️ Padrão de Commits

Todos os commits do repositório seguem rigorosamente a convenção do [Conventional Commits](https://www.conventionalcommits.org/):
- `feat:` Inclusão de novos scripts executáveis ou novas funcionalidades.
- `docs:` Adição ou aprimoramento de arquivos Markdown de resumo, slides em PDF ou notebooks.
- `refactor:` Padronizações estruturais de nomenclatura e organização.
- `chore:` Configurações auxiliares de ambiente, `.gitignore` e dependências.

---
*Mantido para fins de estudo contínuo em Inteligência Artificial e Machine Learning.*
