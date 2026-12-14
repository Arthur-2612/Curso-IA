# Aula 08 — AutoML e Tuning de Modelos

> 🧩 Módulo: **Tópicos Avançados de Machine Learning**  
> 📍 Foco: Parâmetros vs. Hiperparâmetros, Domínios e Hiperparâmetros Condicionais, Ótimo Local vs. Global, Espaço de Busca, Estratégias de Busca (Grid Search, Random Search, Otimização Bayesiana, Algoritmos Genéticos, CMA-ES), Multi-Fidelity, Curva de Aprendizado (Freeze-Thaw, HyperBand e BOHB).

Construir pipelines de Machine Learning de alta performance envolve processos complexos, alto custo humano e computacional e riscos significativos. O **AutoML (*Automated Machine Learning*)** surge não apenas para automatizar tarefas repetitivas, mas para **encontrar configurações de algoritmos e hiperparâmetros com performance superior à busca manual** (`8.1.AutoML e Tunning de Modelos.pdf` e `8.2.AutoML e Tunning de Modelos.pdf`).

---

## 1. Parâmetros vs. Hiperparâmetros (`8.1.AutoML e Tunning de Modelos.pdf`)

| Conceito | Quem define? | Quando é definido? | Exemplos |
| :--- | :--- | :--- | :--- |
| **Hiperparâmetros** | Cientista de dados / AutoML | **Antes** do treinamento | `Batch size`, `Learning rate`, `Epochs`, `max_depth`, `n_estimators`, `Search Algorithm`, `ADTree` |
| **Parâmetros** | O próprio algoritmo | **Durante** o treinamento | Pesos de uma rede neural, coeficientes de regressão, grafo e Tabelas de Probabilidade (CPTs) de uma Rede Bayesiana |

### 1.1 Classificação e Domínios dos Hiperparâmetros
- **Hiperparâmetros de Modelo:** Interferem diretamente na estrutura/capacidade preditiva do modelo.
- **Hiperparâmetros de Algoritmo:** Interferem na velocidade e dinâmica do processo de aprendizado (ex.: *learning rate*, *batch size*).
- **Domínios:**
  - **Inteiros:** ex. `epochs`, `max_depth`.
  - **Valores Reais:** ex. `learning_rate`, regularização `C`.
  - **Binários:** ex. normalizar atributos (`True`/`False`).
  - **Categóricos:** ex. tipo de estimador, função de ativação.
- **Hiperparâmetros Condicionais:** A escolha de um hiperparâmetro habilita ou invalida outros (ex.: o método de busca depende do avaliador selecionado).

### 1.2 Impacto Financeiro de Escapar de um Ótimo Local
Nos slides, um sistema de detecção de fraude no varejo (10.000 transações/dia, ticket médio R\$ 100,00) com 1% de Falsos Positivos (R\$ 300k/mês) e 0,5% de Falsos Negativos (R\$ 150k/mês) perde **R\$ 450.000/mês**.  
Um tuning fino que reduz os Falsos Positivos em apenas **0,5%** (de 1% para 0,5%) economiza **R\$ 150.000 por mês** (reduzindo a perda total para R\$ 300.000/mês)!

---

## 2. Os 3 Pilares de uma Técnica de AutoML (`8.2.AutoML e Tunning de Modelos.pdf`)

1. **Espaço de Busca (*Search Space*):**  
   Conjunto de algoritmos e faixas de hiperparâmetros candidatos. No exemplo dos slides, testar exaustivamente 3 classificadores (A, B, C) gera **1.220.500 combinações** (~2,3 anos a 1 min/treino!). Podar classificadores e faixas ineficientes reduz o espaço em **90%** (para 120.050).

2. **Estratégia de Busca (*Search Strategy*):**
   - **Grid Search:** Testa exaustivamente todas as combinações de uma grade fixa. Simples, mas sofre com explosão combinatória.
   - **Random Search:** Amostra combinações aleatórias até atingir um limite de iterações ou tempo. Frequentemente supera o Grid Search quando apenas poucos hiperparâmetros realmente importam.
   - **Otimização Bayesiana:** Iterativa e inteligente — constrói um **modelo substituto (*surrogate model*)** barato para estimar a performance e escolher os próximos hiperparâmetros mais promissores.
   - **Algoritmos Genéticos:** Evolui gerações de configurações aplicando **elitismo**, **crossover** e **mutação**.
   - **CMA-ES (*Covariance Matrix Adaptation Evolution Strategy*):** Estratégia evolutiva contínua que adapta a matriz de covariância da distribuição de busca rumo à região ótima.

3. **Medida de Performance:**  
   Métrica objetivo que guia a otimização (ex.: `RMSE`, `MSE`, `MPE`, `F1-Score`, `ROC-AUC`).

---

## 3. Otimização Multi-Fidelity e Curva de Aprendizado

Para acelerar ainda mais a busca sem perder qualidade, técnicas **Multi-Fidelity** avaliam candidatos rapidamente com menor custo antes de investir recursos completos:
- Usar um **subconjunto de partições** na validação cruzada.
- Treinar com uma **parte dos dados** (ou imagens reduzidas).
- Rodar **poucas iterações / epochs** inicialmente.
- Testar **subconjuntos de atributos** ou o domínio de apenas um hiperparâmetro por vez.

### Métodos Baseados em Curva de Aprendizado
Em vez de treinar todas as configurações até o fim, interrompem-se cedo configurações ruins:
- **Freeze-Thaw Bayesian Optimization:** Treina até um ponto, "congela" configurações e retoma apenas as mais promissoras.
- **HyperBand:** Seleciona configurações aleatórias e aloca mais recursos sucessivamente às melhores (*Successive Halving*).
- **BOHB (*Bayesian Optimization and HyperBand*):** Combina o poder da Otimização Bayesiana com a eficiência de alocação de recursos do HyperBand.

---

## 4. Laboratório Prático

Execute o script desta aula (usando a base real `Churn_treino.csv` para comparar Baseline, `GridSearchCV`, `RandomizedSearchCV` e simulação Multi-Fidelity + impacto financeiro dos slides):

```bash
python TOPICOS_AVANCADOS_DE_MACHINE_LEARNING/AULA_08/aula_08_exemplo.py
```

Consulte também os notebooks originais `AutoML.ipynb` e `AutoMLH2O.ipynb`.

> 📌 **Boas práticas:** Fixe sempre `random_state` durante o tuning para garantir experimentos reproduzíveis e comparações justas entre estratégias.
