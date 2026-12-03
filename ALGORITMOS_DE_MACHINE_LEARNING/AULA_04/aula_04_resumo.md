# Aula 04 — Árvores de Decisão (Decision Trees)

> 🧩 Módulo: **Algoritmos de Machine Learning**  
> 📍 Foco: Estrutura de Árvores de Decisão, Entropia de Shannon, Ganho de Informação, Impureza de Gini, Algoritmos ID3 / C4.5 / CART, Poda e Regularização.

As **Árvores de Decisão** constituem uma das famílias de algoritmos mais intuitivas, poderosas e interpretáveis do aprendizado supervisionado. Elas funcionam dividindo recursivamente o espaço de dados através de testes lógicos simples (como *"Idade > 30?"* ou *"Salário > 5000?"*), formando uma hierarquia similar a um fluxograma de decisão humana.

---

## 1. Anatomia de uma Árvore de Decisão

Uma árvore é composta por 4 elementos principais:

```
                  [ Nó Raiz (Root Node) ]         ◄── Primeiro teste (atributo mais discriminante)
                       /           \
                      /             \
       [ Nó Interno (Decisão) ]   [ Nó Folha (Leaf) ]  ◄── Predição de Classe ou Valor
              /         \
             /           \
     [ Folha ]         [ Folha ]
```

1. **Nó Raiz (*Root Node*):** O ponto de partida onde todo o conjunto de dados é avaliado pela primeira vez. Ele contém o atributo que melhor separa as classes.
2. **Nós Internos (*Decision Nodes*):** Pontos intermediários de decisão onde novos testes condicionais são aplicados.
3. **Ramos (*Branches*):** Os caminhos direcionados resultantes do teste (ex: "Verdadeiro" ou "Falso").
4. **Nós Folhas (*Leaf Nodes* / Terminais):** Os nós finais da árvore que não se dividem mais. Eles contêm a decisão final:
   - Em **Classificação**: a classe majoritária (ou probabilidade de cada classe).
   - Em **Regressão**: o valor numérico médio dos registros que caíram naquela folha.

---

## 2. Como a Árvore Escolhe a Melhor Divisão? (Critérios de Pureza)

O objetivo central do algoritmo em cada nó é encontrar a característica e o ponto de corte que resultem nos subconjuntos mais **puros** possíveis (ou seja, onde a maioria dos exemplos pertença a uma única classe).

### 2.1 Entropia e Ganho de Informação (Algoritmos ID3 e C4.5)

A **Entropia de Shannon** mede o grau de desordem ou incerteza em um conjunto de dados $S$:

$$H(S) = - \sum_{i=1}^c p_i \log_2(p_i)$$

Onde:
- $c$ é o número de classes.
- $p_i$ é a proporção de exemplos da classe $i$ no nó.

> 💡 **Intuição da Entropia:**
> - Se todas as amostras pertencem à mesma classe: $H(S) = 0$ (**Pureza máxima**, incerteza zero).
> - Se as amostras estiverem igualmente divididas (50% Classe A, 50% Classe B): $H(S) = 1.0$ (**Impureza máxima**).

O **Ganho de Informação (*Information Gain* - IG)** mede quanto a incerteza diminui após dividir o conjunto $S$ usando um atributo $A$:

$$IG(S, A) = H(S) - \sum_{v \in \text{Valores}(A)} \frac{|S_v|}{|S|} H(S_v)$$

O algoritmo testa todos os atributos possíveis e escolhe aquele que proporciona o **maior Ganho de Informação**.

### 2.2 Impureza de Gini (Algoritmo CART - Padrão do Scikit-Learn)

O índice Gini mede a probabilidade de um elemento aleatório ser incorretamente classificado se for rotulado aleatoriamente de acordo com a distribuição de classes do nó:

$$Gini(S) = 1 - \sum_{i=1}^c p_i^2$$

- **Nó puro:** $Gini = 1 - (1^2) = 0$.
- **Divisão balanceada binária (50%/50%):** $Gini = 1 - (0.5^2 + 0.5^2) = 0.5$.
- **Vantagem computacional:** O cálculo de Gini não utiliza logaritmos, sendo significativamente mais rápido para calcular do que a Entropia.

### 2.3 A Fraqueza do Ganho de Informação e a Razão de Ganho (Gain Ratio - C4.5)

O Ganho de Informação padrão ($IG$) possui um viés perigoso: ele favorece atributos com um número muito alto de valores distintos (alta cardinalidade), como o `ID_Cliente` ou `CPF`. Se dividirmos os dados pelo `CPF`, cada folha terá apenas 1 cliente, gerando pureza aparente de 100%, mas com generalização nula.

O algoritmo **C4.5** resolve isso utilizando a **Razão de Ganho (*Gain Ratio*)**, que normaliza o $IG$ pela "entropia intrínseca" da própria divisão (*Split Information*):

$$\text{SplitInfo}(S, A) = - \sum_{v \in \text{Valores}(A)} \frac{|S_v|}{|S|} \log_2 \left(\frac{|S_v|}{|S|}\right)$$

$$\text{GainRatio}(S, A) = \frac{IG(S, A)}{\text{SplitInfo}(S, A)}$$

Atributos com excesso de categorias distintas são severamente penalizados pelo alto valor no denominador, restaurando o equilíbrio.

### 2.4 Poda por Complexidade de Custo (*Cost-Complexity Pruning* / $\alpha$)

No Scikit-Learn, a poda pós-crescimento é parametrizada pelo coeficiente `ccp_alpha` ($\alpha \ge 0$), minimizando a função de custo:

$$R_\alpha(T) = R(T) + \alpha |T|$$

Onde $R(T)$ é a taxa de erro de classificação da árvore e $|T|$ é o número de folhas terminais. Valores maiores de $\alpha$ forçam a poda de nós menos informativos, resultando em árvores menores e mais generalistas.

---

## 3. O Problema do Overfitting (Superajuste)

Se deixada crescer livremente, uma árvore de decisão continuará criando divisões até que cada folha contenha apenas um único registro. Quando isso acontece:
- O modelo atinge 100% de acurácia no treino.
- Ele **"decora" o ruído e as anomalias** dos dados de treino.
- Apresenta péssima capacidade de generalização ao receber dados novos de teste (**alto Overfitting**).

### Estratégias de Controle e Regularização (Hiperparâmetros):
1. **`max_depth` (Profundidade Máxima):** Limita quantos níveis a árvore pode crescer.
2. **`min_samples_split` (Mínimo de Amostras para Divisão):** Número mínimo de observações necessárias para permitir que um nó seja dividido.
3. **`min_samples_leaf` (Mínimo de Amostras na Folha):** Garante que nenhuma folha final tenha menos do que $N$ exemplos, suavizando previsões extremas.
4. **Poda (*Pruning* / `ccp_alpha`):** Técnica onde a árvore é primeiro deixada crescer e depois ramos que agregam pouco poder preditivo são podados retroativamente.

---

## 4. Vantagens e Limitações

| Vantagens | Limitações |
| :--- | :--- |
| **Interpretabilidade total:** Gera regras lógicas simples e transparentes (White Box). | **Alta variância:** Uma pequena alteração nos dados de treino pode gerar uma árvore totalmente diferente. |
| **Não exige normalização/padronização:** Escalas numéricas diferentes não afetam as divisões. | **Tendência severa a Overfitting** se não for podada ou limitada. |
| **Suporta dados mistos:** Trata variáveis contínuas e categóricas com facilidade. | Dificuldade em capturar relações oblíquas complexas (as divisões são sempre retangulares/ortogonais). |
