# Aula 06 — Aprendizado Baseado em Instância (Instance-Based Learning) & KNN

> 🧩 Módulo: **Algoritmos de Machine Learning**  
> 📍 Foco: Paradigma Eager vs. Lazy Learning, Algoritmo K-Nearest Neighbors (KNN), Métricas de Distância (Euclidiana, Manhattan, Minkowski), Importância da Padronização e a Maldição da Dimensionalidade.

O **Aprendizado Baseado em Instância** (*Instance-Based Learning*) adota uma filosofia radicalmente diferente da maioria dos modelos de Machine Learning: em vez de construir um modelo matemático explícito durante o treinamento, ele simplesmente **memoriza** os dados de treino e adia todo o esforço de processamento para o momento da consulta.

---

## 1. O Dilema: Eager Learning vs. Lazy Learning

| Característica | Eager Learning (Ansioso) | Lazy Learning (Preguiçoso / Instância) |
| :--- | :--- | :--- |
| **Exemplos de Algoritmos** | Regressão Linear, Árvore de Decisão, Naive Bayes, Redes Neurais | **K-Nearest Neighbors (KNN)**, Case-Based Reasoning |
| **Fase de Treino (`fit`)** | Lenta e pesada: ajusta pesos, busca regras e constrói a função $f(x)$. | Praticamente instantânea: apenas armazena os dados na memória. |
| **Fase de Teste/Predição (`predict`)** | Ultrarrápida: basta aplicar a fórmula ou percorrer a árvore. | Lenta: calcula a distância do novo ponto para **todos** os pontos do histórico. |
| **Uso de Memória em Produção** | Baixo: os dados de treino podem ser descartados; guarda-se apenas o modelo. | Alto: o conjunto de treino inteiro precisa residir na memória RAM. |
| **Adaptabilidade** | Difícil: novos dados exigem retreinar todo o modelo. | Fácil: basta adicionar as novas linhas à tabela de dados. |

---

## 2. Como Funciona o Algoritmo K-Nearest Neighbors (KNN)?

A intuição do KNN é resumida pelo ditado popular: *"Diga-me com quem andas e te direi quem és"*.

Ao receber uma nova observação $\mathbf{x}_{\text{novo}}$:
1. O algoritmo calcula a distância matemática entre $\mathbf{x}_{\text{novo}}$ e **todas** as amostras presentes no conjunto de dados de treino.
2. Identifica os **$k$ vizinhos mais próximos** (com as menores distâncias).
3. Realiza a predição:
   - **Em Classificação:** aplica a **votação majoritária** entre os $k$ vizinhos (a classe mais frequente vence).
   - **Em Regressão:** calcula a **média aritmética** (ou média ponderada pelo inverso da distância) dos valores dos $k$ vizinhos.

```
       Feature 2 ▲
                 │      ▲ Classe A
                 │   ▲     ▲
                 │      ? (Novo Ponto)
                 │    ■    ■
                 │       ■   ■ Classe B
                 └────────────────────────► Feature 1
```

---

## 3. Métricas de Distância

A definição de "proximidade" depende da métrica geométrica escolhida para o espaço vetorial:

### 3.1 Distância Euclidiana (Norma $L_2$)
A distância em linha reta no espaço euclidiano (métrica padrão mais comum):

$$d(\mathbf{p}, \mathbf{q}) = \sqrt{\sum_{i=1}^n (p_i - q_i)^2}$$

### 3.2 Distância de Manhattan (Norma $L_1$ / Taxicab)
A soma das diferenças absolutas ao longo de cada eixo perpendicular (como andar em quarteirões de uma cidade):

$$d(\mathbf{p}, \mathbf{q}) = \sum_{i=1}^n |p_i - q_i|$$

### 3.3 Distância de Minkowski (Generalização)
Fórmula paramétrica parametrizada por $p$:

$$d(\mathbf{p}, \mathbf{q}) = \left( \sum_{i=1}^n |p_i - q_i|^p \right)^{1/p}$$

- Quando $p = 1$: equivale a Manhattan.
- Quando $p = 2$: equivale a Euclidiana.

### 3.4 Ponderação por Distância (*Distance Weights*)

No KNN padrão (`weights='uniform'`), todos os $k$ vizinhos têm exatamente o mesmo peso no voto da maioria. No entanto, um vizinho a 0.01 de distância frequentemente carrega muito mais relevância que outro a 4.5 de distância.

Ao utilizar `weights='distance'`, cada vizinho recebe um peso proporcional ao inverso de sua distância:

$$w_i = \frac{1}{d(\mathbf{x}_{\text{novo}}, \mathbf{x}_i)}$$

Assim, vizinhos extremamente próximos exercem influência decisiva sobre o resultado final.

### 3.5 Estruturas de Indexação Espacial: KD-Tree e Ball Tree

Calcular distâncias contra todos os pontos por força bruta (*Brute Force*) tem custo $O(N \cdot D)$. Para acelerar a busca em bases de dados maiores:
- **KD-Tree:** Divide o espaço em hiper-retângulos ortogonais aos eixos coordenados (excelente para até $\sim 20$ dimensões).
- **Ball Tree:** Particiona o espaço em hiper-esferas aninhadas, superando o KD-Tree quando os dados residem em dimensões mais altas.

---

## 4. O Fator Crítico: Escalonamento de Características (*Feature Scaling*)

> 🚨 **REGRA DE OURO DO KNN:** O KNN é extremamente vulnerável a disparidades de escala entre as variáveis!

Imagine um dataset com duas variáveis:
- `Idade`: varia de 18 a 80 (escala de dezenas).
- `Salário`: varia de R\$ 1.500 a R\$ 50.000 (escala de dezenas de milhares).

Ao calcular $(p_{\text{salário}} - q_{\text{salário}})^2$, a diferença de salários produzirá números na casa dos milhões, tornando a diferença de idade estatisticamente irrelevante para a distância euclidiana.

**Solução Obrigatória:** Aplicar **Padronização** (`StandardScaler` — média 0, desvio-padrão 1) ou **Normalização** (`MinMaxScaler` — escala 0 a 1) antes de treinar e inferir com o KNN.

---

## 5. Como Escolher o Melhor Valor de $k$?

- **$k$ muito pequeno (ex: $k = 1$):**  
  - O modelo se torna hipersensível a ruídos, anomalias e outliers.
  - As fronteiras de decisão tornam-se pontiagudas e recortadas (**Alto Overfitting / Alta Variância**).
- **$k$ muito grande (ex: $k = N$):**  
  - O modelo simplesmente prevê a classe majoritária global de todo o dataset.
  - Perde totalmente os padrões locais (**Alto Underfitting / Alto Viés**).
- **Boas práticas:**
  - Em classificação binária, use valores **ímpares** ($k = 3, 5, 7, 9\dots$) para evitar empates técnicos na votação.
  - Regra prática inicial: $k \approx \sqrt{N}$ (onde $N$ é o número de amostras).
  - O método ideal é encontrar o melhor $k$ via **GridSearchCV** ou validação cruzada.

---

## 6. A Maldição da Dimensionalidade (*Curse of Dimensionality*)

Conforme o número de variáveis preditoras (dimensões) cresce:
- O volume do espaço geométrico cresce exponencialmente.
- Os pontos de dados tornam-se extremamente esparsos e isolados.
- Em 50 ou 100 dimensões, a distância euclidiana entre o ponto mais próximo e o ponto mais distante torna-se praticamente idêntica, destruindo a capacidade discriminativa do KNN.
- **Remédio:** Realizar seleção de atributos (*Feature Selection*) ou redução de dimensionalidade (*PCA*) antes de rodar o KNN.
