# Aula 05 — Técnicas Avançadas de Clusters

> 🧩 Módulo: **Tópicos Avançados de Machine Learning**  
> 📍 Foco: Tendência de Agrupamento (Estatística de Hopkins e VAT), Escolha do Número Ideal de Clusters (Elbow, Silhueta, Gap Statistic, Índice de Hubert e D-Index), Validação Interna (Índice de Dunn) e Comparação de Agrupadores.

Algoritmos como o **K-Means** sempre forçarão a divisão dos dados em $K$ grupos — mesmo que os dados sejam completamente aleatórios e não possuam estrutura natural de agrupamento! Por isso, uma análise profissional de clustering precisa responder a **quatro perguntas fundamentais** (`5.1.Técnicas Avançadas de Clusters.pdf`).

---

## 1. As 4 Perguntas Fundamentais do Clustering

1. **De fato existem clusters nos dados?** (*Clustering Tendency*)
2. **Qual é o número ideal de clusters ($K$)?** (Não podemos depender de conhecer os rótulos previamente!)
3. **Foram produzidos bons clusters?** (Validação interna de coesão e separação)
4. **Usamos o melhor agrupador?** (Comparar K-Means, Hierárquico, DBSCAN, PAM/K-Medoids, etc.)

---

## 2. De Fato Existem Clusters nos Dados?

Antes de rodar qualquer algoritmo de agrupamento, avaliamos a **tendência de agrupamento**:

### 2.1 Estatística de Hopkins ($H$)
Compara as distâncias aos vizinhos mais próximos dos pontos reais ($w_i$) com as distâncias de pontos gerados uniformemente ao acaso no mesmo espaço ($u_i$):

$$H = \frac{\sum_{i=1}^{m} u_i}{\sum_{i=1}^{m} u_i + \sum_{i=1}^{m} w_i}$$

- **Interpretação clássica** (conforme a convenção do algoritmo usado, ex.: `hopkins.py`):
  - Valores próximos de **0,5** indicam dados distribuídos de forma **aleatória/uniforme** (sem estrutura real de clusters).
  - Valores afastados de 0,5 (próximos de **0** na formulação $w/(u+w)$ ou próximos de **1** na formulação $u/(u+w)$) indicam **forte tendência de agrupamento** (nos slides: comparação visual entre Iris real e dados aleatórios).

### 2.2 VAT (*Visual Assessment of Tendency*)
Ordena a matriz de dissimilaridade (distâncias par a par) de forma que pontos próximos fiquem adjacentes e exibe um mapa de calor (*heatmap*):
- **Quadrados escuros bem definidos ao longo da diagonal:** Forte evidência de clusters naturais (ex.: Iris).
- **Padrão difuso / "ruído de TV":** Ausência de clusters bem definidos.

---

## 3. Qual o Número Ideal de Clusters ($K$)?

Como em problemas não supervisionados não conhecemos os rótulos, combinamos múltiplas técnicas:
- **Método do Cotovelo (*Elbow Method*):** Analisa a redução da soma dos quadrados intra-cluster (WCSS / Inércia) conforme $K$ cresce, buscando o ponto de inflexão.
- **Silhueta Média (*Average Silhouette*):** Mede coesão vs. separação no intervalo $[-1, 1]$; busca-se o $K$ que **maximiza** a silhueta média.
- **Estatística Gap (*Gap Statistic*):** Compara o logaritmo da dispersão intra-cluster nos dados reais com o esperado em uma distribuição nula aleatória de referência.
- **Índice de Hubert e D-Index:** Métodos gráficos (muito usados via `NbClust`) onde buscamos um **"joelho" ou pico acentuado** na curva de segunda diferença para identificar o número ótimo de grupos.

---

## 4. Foram Produzidos Bons Clusters? (Índice de Dunn)

Um **bom cluster** deve satisfazer simultaneamente dois critérios geométricos:
1. **Diâmetro interno pequeno** (alta coesão: pontos do mesmo cluster bem próximos entre si).
2. **Distância entre clusters grande** (alta separação: grupos distintos bem afastados).

O **Índice de Dunn** sintetiza exatamente essa razão:

$$\text{Dunn} = \frac{\min_{i \neq j} d(C_i, C_j)}{\max_{k} \text{diam}(C_k)}$$

> 🎯 **Objetivo:** **Maximizar** o Índice de Dunn! Quanto maior o valor, mais compactos e bem separados são os clusters.

---

## 5. Laboratório Prático

Execute o script desta aula (calculando Hopkins, Elbow, Silhueta, Índice de Dunn e comparando K-Means, Agglomerative Clustering e DBSCAN):

```bash
python TOPICOS_AVANCADOS_DE_MACHINE_LEARNING/AULA_05/aula_05_exemplo.py
```

Consulte também os notebooks originais `Cluster.ipynb`, `BestCluster.ipynb` e os módulos auxiliares `hopkins.py`, `metric.py` e `visual_assessment_of_tendency.py`.

> ⚠️ **Atenção:** Como Hopkins, Silhueta e Dunn dependem de distâncias euclidianas, padronize os atributos com `StandardScaler` antes de agrupar.
