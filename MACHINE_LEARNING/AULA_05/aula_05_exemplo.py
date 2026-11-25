"""
Aula 05: Agrupamentos (Clustering)
Exemplo Prático e Didático em Python

Este script demonstra na prática os conceitos fundamentais da Aula 05:
1. Geração de dados de agrupamento sintéticos com ruídos propositais
2. Padronização de dados (StandardScaler) indispensável para algoritmos de distância
3. Aplicação do K-Means (e demonstração de como ele é forçado a absorver ruídos)
4. Aplicação do DBSCAN (detecção automática de clusters e separação de ruído com rótulo -1)
5. Avaliação da qualidade do agrupamento com Silhouette Score
"""

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

def cabecalho(titulo: str):
    print("\n" + "=" * 70)
    print(f" {titulo.upper()} ")
    print("=" * 70)

# ==============================================================================
# PASSO 1: CRIANDO DADOS SINTÉTICOS COM PONTOS DE RUÍDO (OUTLIERS)
# ==============================================================================
cabecalho("1. Geração dos Dados Sintéticos")

# Criamos 3 grupos (blobs) naturais de clientes
X_blobs, y_true = make_blobs(n_samples=150, centers=3, cluster_std=0.6, random_state=42)

# Adicionamos propositalmente 5 pontos muito dispersos (anomalias/ruídos)
ruidos = np.array([
    [10.0, 10.0],
    [-8.0, 12.0],
    [5.0, -8.0],
    [12.0, -2.0],
    [-10.0, -10.0]
])
X = np.vstack([X_blobs, ruidos])

print(f"Total de instâncias no dataset: {len(X)}")
print(f"• 150 pontos pertencem a 3 grupos reais")
print(f"• 5 pontos são ruídos/outliers propositais")

# ==============================================================================
# PASSO 2: PADRONIZAÇÃO DAS CARACTERÍSTICAS (ESSENCIAL PARA DISTÂNCIAS)
# ==============================================================================
cabecalho("2. Padronização dos Dados (StandardScaler)")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Dados padronizados: média ~ 0 e desvio-padrão ~ 1 em cada dimensão.")

# ==============================================================================
# PASSO 3: APLICAÇÃO DO K-MEANS
# ==============================================================================
cabecalho("3. Execução do K-Means (K = 3)")

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
labels_kmeans = kmeans.fit_predict(X_scaled)

print(f"Centróides encontrados (no espaço padronizado):")
for i, centro in enumerate(kmeans.cluster_centers_):
    print(f"  • Centróide {i}: X = {centro[0]:.2f}, Y = {centro[1]:.2f}")

print("\nDistribuição dos pontos nos clusters do K-Means:")
for cluster_id in range(3):
    total = np.sum(labels_kmeans == cluster_id)
    print(f"  • Cluster {cluster_id}: {total} elementos")

score_kmeans = silhouette_score(X_scaled, labels_kmeans)
print(f"\nSilhouette Score do K-Means: {score_kmeans:.4f} (escala de -1 a 1)")
print("⚠️ Observação: O K-Means forçou os 5 pontos de ruído a entrarem em algum grupo!")

# ==============================================================================
# PASSO 4: APLICAÇÃO DO DBSCAN
# ==============================================================================
cabecalho("4. Execução do DBSCAN (Baseado em Densidade)")

# eps = raio de busca | min_samples = quantidade mínima de pontos para formar núcleo denso
dbscan = DBSCAN(eps=0.4, min_samples=5)
labels_dbscan = dbscan.fit_predict(X_scaled)

clusters_encontrados = set(labels_dbscan) - {-1}
total_ruido = np.sum(labels_dbscan == -1)

print(f"Quantidade de clusters descobertos automaticamente: {len(clusters_encontrados)}")
print(f"Rótulos atribuídos aos dados: {sorted(list(set(labels_dbscan)))}")

for cluster_id in sorted(list(clusters_encontrados)):
    total = np.sum(labels_dbscan == cluster_id)
    print(f"  • Cluster {cluster_id}: {total} elementos")

print(f"  • Ruídos descartados (Rótulo -1): {total_ruido} pontos isolados")

# Calculamos silhouette apenas nos pontos que não são ruído
mascara_validos = labels_dbscan != -1
if len(set(labels_dbscan[mascara_validos])) > 1:
    score_dbscan = silhouette_score(X_scaled[mascara_validos], labels_dbscan[mascara_validos])
    print(f"\nSilhouette Score do DBSCAN (desconsiderando ruídos): {score_dbscan:.4f}")

print("\n" + "=" * 70)
print(" CONCLUSÃO COMPARATIVA ")
print("=" * 70)
print("• K-Means: Requer definir K a priori e é vulnerável a ruídos/outliers.")
print("• DBSCAN : Descobre o número de clusters sozinho e isola ruídos com perfeição!")
print("=" * 70)

if __name__ == "__main__":
    pass
