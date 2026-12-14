# Módulo 04 — Tópicos Avançados de Machine Learning

> 💡 **Objetivo:** Aprofundar o domínio de técnicas avançadas de Ciência de Dados e Engenharia de Machine Learning: engenharia e seleção de atributos, inferência estatística sobre modelos, matrizes de custo, validação avançada de clusters, classificação multilabel, dados desbalanceados e AutoML/Tuning.

Bem-vindo ao módulo de **Tópicos Avançados de Machine Learning**! Seguindo o mesmo padrão pedagógico dos módulos anteriores, cada aula reúne:
- 📑 Os **slides originais em PDF** do curso.
- 📘 Um **resumo teórico aprofundado (`aula_XX_resumo.md`)** cobrindo conceitos, deduções matemáticas e regras práticas.
- 🐍 Um **script prático em Python (`aula_XX_exemplo.py`)**, autônomo, comentado e pronto para execução.
- 📓 Os **notebooks interativos originais (`.ipynb`)**, módulos auxiliares e datasets reais.

---

## 🗺️ Mapa de Aulas e Tópicos

| Aula | Tópico Principal | Foco Teórico e Prático | Script Prático |
| :---: | :--- | :--- | :--- |
| **[Aula 01](AULA_01/)** | **Engenharia de Atributos, PCA e Seleção** | Valores faltantes, outliers (3-sigma), binning, decomposição de datas, PCA, ANOVA e Qui-Quadrado. | `aula_01_exemplo.py` |
| **[Aula 02](AULA_02/)** | **Variabilidade de Modelos** | Incerteza amostral, risco de ROI, Intervalo de Confiança para a Média e para a Proporção. | `aula_02_exemplo.py` |
| **[Aula 03](AULA_03/)** | **Desempenho de Modelos (Teste de Hipótese)** | Teste Z bicaudal para duas médias, valor-p, nível de significância ($\alpha$) e custo computacional. | `aula_03_exemplo.py` |
| **[Aula 04](AULA_04/)** | **Custo e Classificação Sensível ao Custo** | Custos assimétricos (FP vs. FN), matriz financeira de prejuízo e otimização de limiar (*threshold*). | `aula_04_exemplo.py` |
| **[Aula 05](AULA_05/)** | **Técnicas Avançadas de Clusters** | Estatística de Hopkins, VAT, Elbow, Silhueta, Gap, Hubert/D-Index e Índice de Dunn. | `aula_05_exemplo.py` |
| **[Aula 06](AULA_06/)** | **Classificação Multilabel & Métricas** | Binary Relevance, Classifier Chains, Label Powerset, Exact Match e Hamming Loss. | `aula_06_exemplo.py` |
| **[Aula 07](AULA_07/)** | **Datasets Desbalanceados** | Armadilha da acurácia, `class_weight`, Undersampling, Oversampling e SMOTE. | `aula_07_exemplo.py` |
| **[Aula 08](AULA_08/)** | **AutoML e Tuning de Modelos** | Parâmetros vs. Hiperparâmetros, Espaço de Busca, Grid/Random Search, Bayesiano, Genéticos, Multi-Fidelity e HyperBand/BOHB. | `aula_08_exemplo.py` |

---

## 🌟 Script Master Consolidado

Para executar uma demonstração panorâmica percorrendo todos os 8 tópicos avançados em sequência:

```bash
python TOPICOS_AVANCADOS_DE_MACHINE_LEARNING/topicos_avancados_ml_consolidado.py
```

---

## 🛠️ Como Executar os Códigos

Certifique-se de ter as dependências instaladas:
```bash
pip install -r requirements.txt
```

Para rodar qualquer aula individualmente:
```bash
python TOPICOS_AVANCADOS_DE_MACHINE_LEARNING/AULA_01/aula_01_exemplo.py
python TOPICOS_AVANCADOS_DE_MACHINE_LEARNING/AULA_02/aula_02_exemplo.py
# ... e assim por diante até a AULA_08.
```

> ✅ Todos os scripts `aula_XX_exemplo.py` são autônomos e podem ser executados diretamente a partir da raiz do repositório.
