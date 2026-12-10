"""
Aula 05: Técnicas Avançadas de Clusters
Exemplo Prático e Didático em Python

Neste script, você aprenderá:
1. Tendência de Agrupamento: Estatística de Hopkins (Iris real vs. dados uniformes aleatórios).
2. Número Ideal de Clusters (K): Método do Cotovelo (Inércia) e Silhueta Média.
3. Qualidade dos Clusters: Implementação e cálculo do Índice de Dunn.
4. Comparação de diferentes agrupadores: K-Means, Agglomerative Clustering e DBSCAN.
"""

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def divisor(titulo: str) -> None:
    print("\n" + "=" * 72)
    print(f" {titulo.upper()} ")
    print("=" * 72)


def estatistica_hopkins(X: np.ndarray, seed: int = 42) -> float:
    """
    Calcula a Estatística de Hopkins H = sum(u) / (sum(u) + sum(w)).
    • H próximo de 0.5: dados aleatórios (sem estrutura de cluster).
    • H próximo de 1.0: forte tendência de agrupamento.
    """
    rng = np.random.default_rng(seed)
    n, d = X.shape
    m = max(1, int(0.15 * n))

    idx = rng.choice(n, size=m, replace=False)
    amostra_real = X[idx]

    mins, maxs = X.min(axis=0), X.max(axis=0)
    amostra_aleatoria = rng.uniform(mins, maxs, size=(m, d))

    nn = NearestNeighbors(n_neighbors=2).fit(X)
    dist_u, _ = nn.kneighbors(amostra_aleatoria, n_neighbors=1)
    dist_w, _ = nn.kneighbors(amostra_real, n_neighbors=2)

    u_sum = float(np.sum(dist_u[:, 0]))
    w_sum = float(np.sum(dist_w[:, 1]))  # vizinho 0 é o próprio ponto
    return u_sum / (u_sum + w_sum)


def indice_dunn(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Calcula o Índice de Dunn = min(distância entre clusters) / max(diâmetro interno).
    Quanto MAIOR o valor, melhores e mais bem separados são os clusters.
    """
    clusters_unicos = [c for c in np.unique(labels) if c != -1]
    if len(clusters_unicos) < 2:
        return 0.0

    pontos_por_cluster = [X[labels == c] for c in clusters_unicos]

    # Maior diâmetro interno entre todos os clusters
    max_diametro = 0.0
    for pts in pontos_por_cluster:
        if len(pts) > 1:
            diam = float(np.max(cdist(pts, pts)))
            max_diametro = max(max_diametro, diam)

    # Menor distância entre pontos de clusters diferentes
    min_inter = float("inf")
    for i in range(len(pontos_por_cluster)):
        for j in range(i + 1, len(pontos_por_cluster)):
            dist_ij = float(np.min(cdist(pontos_por_cluster[i], pontos_por_cluster[j])))
            min_inter = min(min_inter, dist_ij)

    return min_inter / max_diametro if max_diametro > 0 else 0.0


# ==============================================================================
# 1. TENDÊNCIA DE AGRUPAMENTO: HOPKINS (IRIS vs. DADOS ALEATÓRIOS)
# ==============================================================================
divisor("1. De Fato Existem Clusters? (Estatística de Hopkins)")

iris = load_iris()
X_iris = StandardScaler().fit_transform(iris.data)

rng = np.random.default_rng(42)
X_aleatorio = rng.uniform(X_iris.min(axis=0), X_iris.max(axis=0), size=X_iris.shape)

h_iris = estatistica_hopkins(X_iris)
h_aleatorio = estatistica_hopkins(X_aleatorio)

print(f"• Hopkins (Dataset Iris Real):   H = {h_iris:.4f}  -> Forte tendência de clusters!")
print(f"• Hopkins (Dados Aleatórios):    H = {h_aleatorio:.4f}  -> Próximo de 0.5 (sem estrutura real)")

# ==============================================================================
# 2. QUAL O NÚMERO IDEAL DE CLUSTERS? (ELBOW + SILHUETA + DUNN)
# ==============================================================================
divisor("2. Escolha do Número Ideal de Clusters (K = 2..6)")

print(f"{'K':>3} | {'Inércia (Elbow)':>16} | {'Silhueta Média':>15} | {'Índice de Dunn':>15}")
print("-" * 60)

for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_iris)
    sil = silhouette_score(X_iris, km.labels_)
    dunn = indice_dunn(X_iris, km.labels_)
    print(f"{k:3d} | {km.inertia_:16.2f} | {sil:15.4f} | {dunn:15.4f}")

# ==============================================================================
# 3. COMPARAÇÃO DE AGRUPADORES (K-MEANS vs. HIERÁRQUICO vs. DBSCAN)
# ==============================================================================
divisor("3. Comparando Diferentes Algoritmos de Agrupamento")

modelos = {
    "K-Means (K=3)": KMeans(n_clusters=3, n_init=10, random_state=42),
    "Hierárquico Ward (K=3)": AgglomerativeClustering(n_clusters=3, linkage="ward"),
    "DBSCAN (eps=0.65, min=5)": DBSCAN(eps=0.65, min_samples=5),
}

for nome, alg in modelos.items():
    labels = alg.fit_predict(X_iris)
    n_clusters = len(set(labels) - {-1})
    ruidos = int(np.sum(labels == -1))
    sil = silhouette_score(X_iris, labels) if n_clusters >= 2 else 0.0
    dunn = indice_dunn(X_iris, labels)
    print(f"• {nome:<26} | Clusters: {n_clusters} | Ruído: {ruidos:2d} | Silhueta: {sil:.4f} | Dunn: {dunn:.4f}")
