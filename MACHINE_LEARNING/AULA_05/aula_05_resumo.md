# 📚 Resumo da Aula 05: Agrupamentos (Clustering)

> **Objetivo:** Compreender de forma aprofundada, intuitiva e prática o universo do **Aprendizado Não Supervisionado** com foco em **Agrupamentos (Clustering)**. Você aprenderá como os algoritmos encontram padrões e grupos naturais em dados sem rótulos, as diferenças entre K-Means, K-Medoids, DBSCAN e Métodos Hierárquicos, como escolher o algoritmo certo e como aplicar tudo isso em Python com código simples e didático.

---

## 📑 Sumário

1. [O Que É Agrupamento (Clustering)?](#1-o-que-é-agrupamento-clustering)
2. [Aplicações no Mundo Real](#2-aplicações-no-mundo-real)
3. [Tipos e Taxonomia de Agrupamentos](#3-tipos-e-taxonomia-de-agrupamentos)
4. [Algoritmos Baseados em Protótipos: K-Means vs. K-Medoids](#4-algoritmos-baseados-em-protótipos-k-means-vs-k-medoids)
5. [Algoritmo Baseado em Densidade: DBSCAN](#5-algoritmo-baseado-em-densidade-dbscan)
6. [Agrupamento Hierárquico e Dendrogramas](#6-agrupamento-hierárquico-e-dendrogramas)
7. [Tabela Comparativa Definitiva](#7-tabela-comparativa-definitiva)
8. [Laboratório Prático em Python](#8-laboratório-prático-em-python)
9. [Armadilhas Comuns e Boas Práticas](#9-armadilhas-comuns-e-boas-práticas)
10. [Resumo em Tópicos e Exercício de Fixação](#10-resumo-em-tópicos-e-exercício-de-fixação)

---

## 1. O Que É Agrupamento (Clustering)?

Na **aprendizagem supervisionada**, cada registro de treino vinha acompanhado de uma "resposta correta" ou rótulo (por exemplo: "fraude ou não fraude", "valor do imóvel"). O modelo apenas aprendia a mapear entradas $X$ para a saída $y$.

No **Agrupamento (Clustering)**, estamos no reino do **Aprendizado Não Supervisionado (Unsupervised Learning)**:
- **Não existe variável alvo ($y$) nem classes pré-definidas.**
- Temos apenas a matriz de características $X$ (atributos como idade, renda, histórico de navegação, coordenadas geográficas, etc.).
- **O Objetivo:** Identificar automaticamente estruturas intrínsecas, afinidades e agrupamentos naturais nos dados. Elementos dentro do mesmo grupo devem ser o mais **semelhantes** possível entre si (alta similaridade intra-cluster) e o mais **distintos** possível de elementos de outros grupos (baixa similaridade inter-cluster).

```
         DADOS NÃO ROTULADOS                  ALGORITMO DE CLUSTERING                CLUSTERS DESCOBERTOS
         
           ●       ●                                                                  (Grupo 1)
       ●      ●         ●                                                             ●   ● ●
                                          ─────────────────────────►                 ●     ●
                 ●     ●                                                              
             ●      ●       ●                                                         (Grupo 2)
                                                                                      ▲ ▲ ▲
                                                                                      ▲   ▲
```

### 💡 Analogia do Mundo Real
> Imagine que você entra em uma grande festa onde não conhece ninguém e ninguém tem crachá. Conforme você observa o salão, percebe naturalmente que:
> - Perto da varanda, há um grupo conversando animadamente sobre futebol.
> - No canto da sala, há pessoas discutindo livros e cinema cult.
> - Na pista de dança, há um grupo focado em eletrônica.
> 
> Ninguém organizou formalmente esses grupos com etiquetas prévias; as pessoas se juntaram espontaneamente por **similaridade de interesses e proximidade**. É exatamente isso que um algoritmo de clustering faz com seus dados!

---

## 2. Aplicações no Mundo Real

O agrupamento é uma das técnicas mais poderosas e lucrativas da ciência de dados:

| Área | Aplicação Prática |
| :--- | :--- |
| **Marketing & Varejo** | **Segmentação de Clientes:** Agrupar clientes por comportamento de compra (frequência, valor gasto, ticket médio) para campanhas de marketing personalizadas. |
| **Redes Sociais** | **Detecção de Comunidades:** Identificar grupos de amigos ou páginas de nichos de interesses semelhantes em redes como Instagram, LinkedIn ou X. |
| **Visão Computacional** | **Segmentação de Imagens:** Agrupar pixels com cores ou texturas similares para destacar objetos, separar o fundo ou processar imagens médicas (ex: tumores em ressonâncias). |
| **Segurança & Fraude** | **Detecção de Anomalias:** Transações bancárias ou acessos a servidores que não pertencem a nenhum cluster natural podem indicar fraudes ou invasões. |
| **Segurança Pública** | **Mapeamento de Crimes (Hotspots):** Agrupar ocorrências por localização e horário para otimizar rotas de patrulhamento da polícia em áreas críticas. |

---

## 3. Tipos e Taxonomia de Agrupamentos

Os algoritmos de agrupamento podem ser categorizados segundo a forma como lidam com a pertinência dos pontos e com o ruído:

```mermaid
flowchart TD
    Tipos["Taxonomia de Agrupamentos"]
    
    Tipos --> Pertinencia["Forma de Pertinência"]
    Pertinencia --> Hard["Completo (Hard): Cada ponto pertence a 1 único grupo"]
    Pertinencia --> Soft["Difuso (Soft/Fuzzy): Pertinência por probabilidade (ex: 70% Grupo A, 30% Grupo B)"]
    Pertinencia --> Overlap["Parcial: Instância pode pertencer formalmente a múltiplos grupos"]
    
    Tipos --> Estrutura["Estrutura dos Grupos"]
    Estrutura --> Particional["Particional: Divide os dados em grupos planos e independentes"]
    Estrutura --> Hierarquico["Hierárquico: Árvore aninhada de grupos e subgrupos"]
    
    Tipos --> Ruido["Tratamento de Ruído"]
    Ruido --> Forcado["Força todos os pontos em algum grupo (ex: K-Means)"]
    Ruido --> FiltraRuido["Permite descartar ruídos e outliers isolados (ex: DBSCAN)"]
```

### Detalhes das Categorias:
1. **Agrupamento Completo (Hard Clustering):**
   - Cada dado pertence estritamente a um único cluster.
   - Exemplo clássico: K-Means.
2. **Agrupamento Difuso (Fuzzy / Soft Clustering):**
   - Cada elemento recebe um grau de associação (probabilidade de 0 a 1) para cada cluster existente.
   - Exemplo: Um usuário consome 70% de conteúdo de tecnologia e 30% de culinária.
3. **Tratamento de Ruído:**
   - **Sem tolerância a ruído:** Força que pontos distantes (outliers) sejam empurrados para o cluster mais próximo, o que pode distorcer a média dos grupos.
   - **Com tolerância a ruído:** Reconhece pontos anômalos isolados e os classifica explicitamente como *outliers/ruído*, protegendo a integridade dos grupos principais.

---

## 4. Algoritmos Baseados em Protótipos: K-Means vs. K-Medoids

Algoritmos baseados em protótipos representam cada grupo por um ponto de referência central (o "protótipo"). O usuário precisa pré-definir a quantidade $K$ de grupos desejada.

```
       K-MEANS (Centróide = Média Virtual)                 K-MEDOIDS (Medóide = Ponto Real Central)
       
              ●       ●                                            ●       ●
                  ✖ (Média calculada)                                  ◉ (Ponto mais central real)
              ●       ●                                            ●       ●
       (✖ não existe no dataset original)               (◉ é uma linha verdadeira do dataset)
```

---

### 4.1 O K-Means

O K-Means é o algoritmo de agrupamento mais popular do mundo devido à sua simplicidade, velocidade e eficiência computacional.

#### Como Funciona (Passo a Passo):
1. **Definir $K$:** O usuário informa quantos clusters quer encontrar (ex: $K = 3$).
2. **Inicializar os Centróides:** O algoritmo escolhe aleatoriamente (ou usando heurísticas inteligentes como K-Means++) $K$ pontos iniciais no espaço.
3. **Atribuição:** Cada ponto do conjunto de dados é associado ao centróide mais próximo, tipicamente calculando a **Distância Euclidiana**:
   $$d(p, q) = \sqrt{\sum_{i=1}^{n} (p_i - q_i)^2}$$
4. **Atualização (Recálculo):** Após todos os pontos terem sido associados, a posição de cada centróide é recalculada tirando a **média aritmética** de todas as coordenadas dos pontos daquele grupo.
5. **Convergência:** Os passos 3 e 4 são repetidos até que os centróides parem de mudar de lugar (ou atinjam o limite máximo de iterações).

#### O Que É o Centróide?
- O centróide é o ponto médio matemático do cluster.
- **Atenção:** O centróide **quase nunca é um dado real** que existia na sua tabela! Ele é uma média abstrata.

---

### 4.2 O K-Medoids

O K-Medoids é uma alternativa robusta ao K-Means.

- Em vez de usar uma média matemática abstrata, o protótipo de cada grupo é um **Medóide**: o **ponto de dados real** mais central e representativo do grupo.
- **Por que usar K-Medoids?**
  - O K-Means é extremamente vulnerável a **outliers**. Um único valor absurdamente alto (por exemplo, o salário do Elon Musk em uma pesquisa sobre renda média de um bairro) puxa a média matemática do centróide para muito longe.
  - O K-Medoids resiste a isso porque ele escolhe o elemento real com a menor soma de distâncias aos outros elementos do cluster (comportamento análogo à mediana em vez da média).
  - Permite o uso de qualquer métrica de distância arbitrária (como Manhattan ou distâncias não Euclidianas).

---

### 4.3 Limitações de K-Means e K-Medoids

Apesar de muito úteis, esses algoritmos têm fraquezas importantes:
1. **Exigem definir $K$ a priori:** Você precisa chutar ou testar vários valores de $K$ (usando métodos como o *Método do Cotovelo / Elbow Method* ou *Silhouette Score*).
2. **Suposição de formato esférico (globular):** Assumem que os clusters são "bolas" simétricas em torno do centro. Se os dados tiverem formatos alongados, curvas ou em formato de lua, eles falham miseravelmente.
3. **Dificuldade com densidades e tamanhos muito diferentes:** Se um cluster tiver 10.000 pontos muito densos e outro tiver 50 pontos espalhados, o algoritmo tende a fatiar o grupo grande de forma artificial.
4. **Obrigatoriedade de agrupar tudo:** Não possuem mecanismo nativo para ignorar ruído; todo outlier é forçado a entrar em um grupo.

---

## 5. Algoritmo Baseado em Densidade: DBSCAN

O **DBSCAN** (*Density-Based Spatial Clustering of Applications with Noise*) é um algoritmo revolucionário que resolve as principais fraquezas do K-Means.

Em vez de procurar "centros", o DBSCAN procura **regiões densas de pontos no espaço separadas por regiões vazias**.

```
               DBSCAN: Formatos Livres e Detecção de Ruído
               
                  ●●●●●●●●●                                  ● (Ruído: isolado)
                ●●         ●●
               ●●    (Cluster 1: Anel)
                ●●         ●●
                  ●●●●●●●●●
                                     ▲▲▲▲▲ (Cluster 2)
                                   ▲▲▲▲▲▲▲
```

### 5.1 Os Dois Hiperparâmetros do DBSCAN
Para usar o DBSCAN, você precisa definir apenas dois parâmetros:
1. **$\epsilon$ (Epsilon / Raio):** O raio da vizinhança circular (ou esférica) ao redor de cada ponto.
2. **`minPts` (Número Mínimo de Pontos):** A quantidade mínima de vizinhos que devem existir dentro do raio $\epsilon$ para que aquela região seja considerada "densa".

### 5.2 Os 3 Tipos de Pontos no DBSCAN

Ao avaliar cada ponto com base no raio $\epsilon$ e no `minPts`:

```mermaid
flowchart LR
    Ponto{"Avaliação do Ponto"}
    Ponto -->|"Vizinhos no raio >= minPts"| Core["🔴 Ponto Central (Core Point)<br>Gera e expande um cluster"]
    Ponto -->|"Vizinhos < minPts, mas toca um Core Point"| Border["🟡 Ponto de Borda (Border Point)<br>Fica no limite externo do cluster"]
    Ponto -->|"Vizinhos < minPts e não toca nenhum Core"| Noise["⚪ Ruído / Outlier (Noise)<br>Não pertence a nenhum grupo (Label = -1)"]
```

1. **Ponto Central (Core Point):** Tem pelo menos `minPts` pontos dentro do raio $\epsilon$ (incluindo ele próprio). Ele é o "coração" denso de um cluster.
2. **Ponto de Borda (Border Point):** Tem menos que `minPts` no seu raio, mas está dentro da vizinhança de algum Ponto Central. Ele marca a fronteira do grupo.
3. **Ruído (Noise Point / Outlier):** Não é nem central nem de borda. Está isolado em uma região de baixa densidade. O DBSCAN **não o agrupa** (costuma receber o rótulo `-1`).

### 5.3 Vantagens e Desvantagens do DBSCAN

- ✅ **Descobre o número de clusters sozinho:** Você não precisa chutar $K$.
- ✅ **Encontra formatos arbitrários:** Identifica formas em espiral, meias-luas, anéis e desenhos complexos.
- ✅ **Imune a ruídos:** Identifica e isola outliers naturalmente.
- ❌ **Dificuldade com densidades variáveis:** Se seu dataset possui um cluster muito compacto e outro cluster muito disperso, um único $\epsilon$ fixo não conseguirá capturar ambos adequadamente.

---

## 6. Agrupamento Hierárquico e Dendrogramas

O **Agrupamento Hierárquico (Hierarchical Clustering)** constrói uma árvore aninhada de clusters, permitindo que você visualize e escolha o nível de detalhe que desejar.

Existem duas abordagens:

```
        AGLOMERATIVA (Bottom-Up)                  DIVISIVA (Top-Down)
        
         1 grande grupo unificado                 1 grande grupo unificado
                 ▲                                        │
             [A, B, C, D]                             [A, B, C, D]
             ▲          ▲                             ▼          ▼
          [A, B]      [C, D]                       [A, B]      [C, D]
          ▲    ▲      ▲    ▲                       ▼    ▼      ▼    ▼
          A    B      C    D                       A    B      C    D
      (Inicia em pontos isolados)             (Inicia em 1 único grupo)
```

1. **Aglomerativa (Bottom-Up - A mais comum):**
   - Começa considerando cada ponto como um cluster independente (se você tem 100 pontos, começa com 100 clusters).
   - A cada iteração, calcula a distância entre todos os clusters e **funde os dois clusters mais próximos**.
   - O processo repete até que todos os pontos estejam unidos em um único super-cluster.
2. **Divisiva (Top-Down):**
   - O caminho inverso: começa com todos os pontos em um único cluster e vai dividindo sucessivamente até que cada ponto fique sozinho.

### O Que É o Dendrograma?
O **Dendrograma** é um gráfico em formato de árvore que ilustra visualmente cada etapa da fusão hierárquica. O eixo vertical representa a distância (dissimilaridade) na qual a fusão ocorreu.
- Ao traçar uma linha horizontal de corte no dendrograma, a quantidade de ramos verticais cortados indica exatamente o número de clusters resultantes!

---

## 7. Tabela Comparativa Definitiva

| Critério | K-Means | K-Medoids | DBSCAN | Hierárquico Aglomerativo |
| :--- | :--- | :--- | :--- | :--- |
| **Tipo de Protótipo** | Centróide (média matemática) | Medóide (ponto real) | Nenhum (baseado em densidade) | Nenhum (baseado em proximidade) |
| **Precisa definir $K$ antes?** | **Sim** (obrigatório) | **Sim** (obrigatório) | **Não** (calcula sozinho) | **Não** (escolhido no corte) |
| **Sensibilidade a Outliers** | ⚠️ Alta (média é distorcida) | 🛡️ Baixa (robusto) | 🛡️ Nula (rotula como ruído) | Média / Variável |
| **Detecta Formatos Arbitrários?** | ❌ Não (apenas esféricos) | ❌ Não (apenas esféricos) | ✅ **Sim** (qualquer geometria) | ✅ Sim (com linkage adequado) |
| **Trata Ruído/Isolados?** | ❌ Não (força em algum cluster) | ❌ Não (força em algum cluster) | ✅ **Sim** (atribui classe `-1`) | ❌ Não (força fusão gradual) |
| **Complexidade Computacional** | ⚡ Rápido e muito escalável | 🐢 Mais lento que K-Means | ⚡ Médio/Rápido | 🐢 Lento para grandes datasets |

---

## 8. Laboratório Prático em Python

Vamos criar um código limpo, didático e 100% reproduzível utilizando o `scikit-learn`. Compararemos o comportamento do **K-Means** e do **DBSCAN** no mesmo conjunto de dados contendo clusters claros e alguns pontos de ruído.

```python
"""
LABORATÓRIO PRÁTICO: K-MEANS vs DBSCAN
Demonstração didática de agrupamento não supervisionado com Scikit-Learn.
"""

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# PASSO 1: CRIANDO DADOS SINTÉTICOS COM ALGUNS RUÍDOS
# ==============================================================================
# Criamos 3 grupos naturais (blobs)
X_blobs, _ = make_blobs(n_samples=150, centers=3, cluster_std=0.6, random_state=42)

# Adicionamos propositalmente 5 pontos dispersos (outliers/ruídos)
ruidos = np.array([
    [10.0, 10.0],
    [-8.0, 12.0],
    [5.0, -8.0],
    [12.0, -2.0],
    [-10.0, -10.0]
])
X = np.vstack([X_blobs, ruidos])

# ==============================================================================
# PASSO 2: PADRONIZAÇÃO DAS CARACTERÍSTICAS (MUITO IMPORTANTE!)
# Algoritmos baseados em distância exigem que as variáveis estejam na mesma escala.
# ==============================================================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Total de registros a serem agrupados: {len(X_scaled)}")
print("-" * 60)

# ==============================================================================
# PASSO 3: APLICANDO O K-MEANS
# ==============================================================================
# Definimos K=3 clusters
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
labels_kmeans = kmeans.fit_predict(X_scaled)

print("📊 RESULTADOS DO K-MEANS:")
print(f"- Quantidade de clusters definidos: {kmeans.n_clusters}")
# Contagem de pontos por cluster no K-Means
for cluster_id in range(3):
    total = np.sum(labels_kmeans == cluster_id)
    print(f"  • Cluster {cluster_id}: {total} elementos associados")

print(f"- Coordenadas dos 3 Centróides encontrados (no espaço padronizado):")
for i, centro in enumerate(kmeans.cluster_centers_):
    print(f"  Centróide {i}: X={centro[0]:.2f}, Y={centro[1]:.2f}")

print("\n⚠️ Note que o K-Means FORÇOU os 5 pontos de ruído a entrarem em algum grupo!")
print("-" * 60)

# ==============================================================================
# PASSO 4: APLICANDO O DBSCAN
# ==============================================================================
# eps: raio de vizinhança | min_samples: pontos mínimos para ser denso
dbscan = DBSCAN(eps=0.4, min_samples=5)
labels_dbscan = dbscan.fit_predict(X_scaled)

# No DBSCAN, pontos com label -1 são classificados como RUÍDO
clusters_encontrados = set(labels_dbscan) - {-1}
total_ruido = np.sum(labels_dbscan == -1)

print("🌐 RESULTADOS DO DBSCAN:")
print(f"- Clusters descobertos automaticamente: {len(clusters_encontrados)}")
print(f"- Rótulos identificados: {sorted(list(set(labels_dbscan)))}")
for cluster_id in sorted(list(clusters_encontrados)):
    total = np.sum(labels_dbscan == cluster_id)
    print(f"  • Cluster {cluster_id}: {total} elementos")
print(f"  • Ruídos descartados (Label -1): {total_ruido} pontos isolados")

print("\n💡 O DBSCAN detectou os clusters naturais e filtrou o ruído sem forçar agrupamento!")
```

### O Que Aprendemos Executando Esse Código?
1. **O K-Means** sempre associa 100% dos dados a algum grupo, mesmo que um ponto esteja a quilômetros de distância no gráfico.
2. **O DBSCAN** não precisou que disséssemos se havia 2, 3 ou 5 grupos; ele detectou os agrupamentos densos e colocou os 5 pontos de teste como `-1` (ruído descartado com sucesso!).

---

## 9. Armadilhas Comuns e Boas Práticas

### ⚠️ Armadilha 1: Esquecer de Padronizar os Dados
Quase todos os algoritmos de clustering calculam a **distância geométrica** (como a distância Euclidiana). Se você tiver uma coluna "Idade" (variando de 18 a 70) e uma coluna "Renda Mensal" (variando de 2.000 a 50.000), a renda terá valores numéricos milhares de vezes maiores. A distância Euclidiana será 99.9% dominada pela renda, e a idade será praticamente ignorada!
- **Regra de Ouro:** Aplique sempre `StandardScaler` ou `MinMaxScaler` antes de rodar K-Means, K-Medoids, DBSCAN ou Hierarchical.

### ⚠️ Armadilha 2: Tentar Avaliar Clustering com Métricas de Classificação
Não use acurácia, matriz de confusão, precisão ou recall para avaliar um modelo de agrupamento se você não possui rótulos reais de teste. Para avaliar agrupamentos sem rótulos, utilize métricas intrínsecas:
- **Silhouette Score (Coeficiente de Silhueta):** Varia de -1 a +1. Mede o quão próximo um ponto está dos membros de seu próprio grupo em relação aos membros do grupo vizinho mais próximo. Valores próximos de +1 indicam agrupamentos excelentes.
- **Inércia / WCSS (Within-Cluster Sum of Squares):** Usada no *Método do Cotovelo* do K-Means.

---

## 10. Resumo em Tópicos e Exercício de Fixação

### 📌 Resumo Rápido em Tópicos:
1. **Aprendizado Não Supervisionado:** Encontra padrões e grupos nos dados sem variáveis de resposta ($y$) ou rótulos pré-existentes.
2. **K-Means:** Baseado em protótipos chamados **centróides** (médias matemáticas). Rápido, mas sensível a outliers e limitado a formatos esféricos.
3. **K-Medoids:** Utiliza pontos reais centrais (**medóides**). Muito mais resistente a ruídos e outliers do que o K-Means.
4. **DBSCAN:** Baseado em **densidade espacial** ($\epsilon$ e `minPts`). Não exige definir o número de grupos a priori, identifica formatos arbitrários e classifica pontos isolados como ruído (`-1`).
5. **Hierárquico Aglomerativo:** Abordagem *Bottom-up* que une pontos iterativamente e gera um **dendrograma** para visualização e escolha de cortes.

---

### 🧠 Exercício Prático de Fixação

Responda mentalmente ou em suas anotações antes de conferir a resposta:

**Cenário:** Você trabalha em um banco digital e precisa construir um sistema para detectar transações suspeitas com cartões de crédito. A maioria das transações legítimas se concentra em faixas habituais de valores, horários e locais, mas os criminosos agem em padrões totalmente isolados e fora do padrão. Além disso, você não sabe antecipadamente quantos grupos de clientes existem.

1. **Qual algoritmo você escolheria: K-Means ou DBSCAN?**
2. **Por quê?**

<details>
<summary>👉 Clique para ver a resposta comentada</summary>

**Resposta:** O **DBSCAN** é a escolha ideal para este cenário.

**Motivos:**
1. **Detecção de Ruído/Outliers:** O DBSCAN classifica automaticamente pontos de baixa densidade que não se conectam a nenhum cluster como **ruído (rótulo -1)**. Esses ruídos são exatamente os candidatos a transações fraudulentas! O K-Means falharia nisso porque ele forçaria a inclusão da fraude em algum grupo legítimo.
2. **Número de Clusters Desconhecido:** O DBSCAN não exige definir o parâmetro $K$ antecipadamente; ele descobre os grupos de comportamentos habituais de forma totalmente orgânica.
</details>
