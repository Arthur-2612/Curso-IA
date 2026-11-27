# Aula 07 — K-Means e Algoritmos de Agrupamento (Clustering)

> 🧩 Módulo: **Algoritmos de Machine Learning**  
> 📍 Foco: Aprendizado Não Supervisionado, Algoritmo K-Means, Centróides, Convergência, Inércia (WCSS), Inicialização K-Means++, Método do Cotovelo e Coeficiente de Silhueta.

Até aqui, exploramos algoritmos supervisionados (onde cada exemplo possui um rótulo $y$ conhecido). O **K-Means**, por sua vez, é o algoritmo mais clássico e popular do **Aprendizado Não Supervisionado** (*Unsupervised Learning*). O objetivo não é prever um rótulo pré-existente, mas sim descobrir agrupamentos naturais e estruturas latentes escondidas dentro dos dados.

---

## 1. O que é Agrupamento (*Clustering*)?

O agrupamento busca particionar um conjunto de dados heterogêneo em $K$ grupos distintos (chamados de **clusters**), satisfazendo duas propriedades essenciais:
1. **Alta homogeneidade interna:** Elementos dentro do mesmo grupo devem ser o mais similares possível entre si.
2. **Alta heterogeneidade externa:** Elementos de grupos diferentes devem ser o mais distantes e distintos possível uns dos outros.

---

## 2. O Passo a Passo do Algoritmo K-Means

O K-Means é um algoritmo iterativo baseado em centróides (centros de gravidade de cada grupo):

```
[1. Definir K e Inicializar Centróides]
                   │
                   ▼
[2. Atribuição: Alocar cada ponto ao Centróide mais próximo]
                   │
                   ▼
[3. Atualização: Recalcular a posição média dos Centróides]
                   │
                   ▼
      Convergência atingida? (Centróides pararam de mover?)
             ├── NÃO ──► Retorna ao Passo 2
             └── SIM ──► Fim do Agrupamento
```

### Detalhamento dos Passos:
1. **Escolha de $K$:** O analista define a quantidade de grupos desejada.
2. **Inicialização:** São sorteados $K$ pontos no espaço para servir como os centróides iniciais $\mu_1, \mu_2, \dots, \mu_K$.
3. **Passo de Atribuição (*Assignment Step*):** Para cada registro $\mathbf{x}_i$ da base, calcula-se a distância euclidiana até todos os $K$ centróides. O registro é alocado ao centróide mais próximo:
   $$C^{(i)} = \arg\min_j ||\mathbf{x}_i - \mu_j||^2$$
4. **Passo de Atualização (*Update Step*):** A nova posição de cada centróide é recalculada calculando a média aritmética de todos os pontos atribuídos àquele cluster:
   $$\mu_j = \frac{1}{|C_j|} \sum_{i \in C_j} \mathbf{x}_i$$
5. **Critério de Parada:** Os passos 3 e 4 repetem-se até que os centróides não sofram mais alterações significativas (ou até atingir o limite `max_iter`).

---

## 3. Função de Custo: Inércia ou WCSS

O objetivo matemático do K-Means é minimizar a **Soma dos Quadrados Dentro dos Clusters** (*Within-Cluster Sum of Squares* - WCSS), também chamada de **Inércia**:

$$\text{Inércia (WCSS)} = \sum_{j=1}^K \sum_{\mathbf{x}_i \in C_j} ||\mathbf{x}_i - \mu_j||^2$$

- Quanto menor a Inércia, mais compactos e coesos são os grupos.
- *Atenção:* Se definirmos $K = N$ (onde cada ponto vira seu próprio cluster), a Inércia será exatamente zero, mas o agrupamento será inútil!

---

## 4. O Problema da Inicialização e o K-Means++

A convergência do K-Means padrão depende fortemente dos pontos sorteados inicialmente. Se dois centróides começarem colados um ao outro, o algoritmo pode convergir para um **mínimo local ruim**.

Para resolver isso, usa-se a inicialização inteligente **K-Means++** (padrão no scikit-learn):
1. O primeiro centróide é escolhido uniformemente ao acaso entre os pontos de dados.
2. Cada centróide subsequente é sorteado com probabilidade proporcional ao quadrado da distância até o centróide mais próximo já existente.
3. Isso garante que os centróides iniciais comecem geometricamente espalhados pelo espaço, acelerando a convergência e evitando armadilhas de mínimos locais.

---

## 5. Como Determinar o Número Ideal de Grupos ($K$)?

Como não temos rótulos verdadeiros, a escolha do $K$ ótimo utiliza técnicas matemáticas de avaliação:

### 5.1 O Método do Cotovelo (*Elbow Method*)
Plota-se o valor da Inércia (eixo Y) em função de diferentes valores de $K$ (eixo X, de 1 a 10).
- Conforme $K$ aumenta, a inércia sempre diminui.
- O $K$ ideal encontra-se no ponto de inflexão da curva (o "cotovelo"), onde aumentos adicionais em $K$ trazem retornos decrescentes marginais na redução da inércia.

### 5.2 O Coeficiente de Silhueta (*Silhouette Score*)
Mede o quanto um ponto está próximo aos membros do seu próprio cluster comparado aos membros do cluster vizinho mais próximo. Varia de **-1 a +1**:

$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$

- **$a(i)$**: Distância média do ponto $i$ aos outros pontos do mesmo cluster (coesão).
- **$b(i)$**: Distância média do ponto $i$ aos pontos do cluster mais próximo concorrente (separação).
- **Interpretação:**
  - Próximo de **+1**: Ponto perfeitamente agrupado e bem longe dos grupos vizinhos.
  - Próximo de **0**: Ponto na fronteira de decisão entre dois clusters.
  - Valores **negativos**: Ponto provavelmente alocado no grupo errado.

### 5.3 Métricas Alternativas: Calinski-Harabasz e Davies-Bouldin

Além do Cotovelo e da Silhueta, a literatura estatística consagra outras duas métricas:
- **Índice Calinski-Harabasz (Critério da Razão de Variâncias):** Razão entre a dispersão inter-cluster e intra-cluster. **Quanto maior o valor, mais densos e bem separados são os clusters.**
- **Índice Davies-Bouldin:** Avalia a similaridade média entre cada cluster e o seu cluster mais próximo. **Quanto menor o valor (mais próximo de 0), melhor é a partição.**

---

## 6. Premissas e Limitações do K-Means
- **Exige padronização prévia:** Como utiliza distâncias euclidianas, variáveis com escalas numéricas maiores dominam os centróides se não forem padronizadas (`StandardScaler`).
- **Assume grupos esféricos e de tamanhos similares:** O K-Means tem dificuldade em identificar padrões com formatos não esféricos (como anéis concêntricos ou luas entrelaçadas), para os quais algoritmos como DBSCAN são mais indicados.
- **Sensível a outliers:** Pontos extremos puxam os centróides em sua direção, distorcendo as médias.
