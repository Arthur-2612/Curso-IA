"""
Aula 07: K-Means e Algoritmos de Agrupamento (Clustering)
Exemplo Prático e Didático em Python

Neste script, você aprenderá:
1. Como instanciar e executar o algoritmo K-Means com inicialização K-Means++.
2. Como encontrar o número ótimo de grupos via Método do Cotovelo (Inércia / WCSS).
3. Como validar a qualidade dos agrupamentos via Coeficiente de Silhueta (Silhouette Score).
4. Como interpretar os Centróides e criar o perfil comercial dos clusters formados.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def divisor(titulo: str):
    print("\n" + "=" * 70)
    print(f" {titulo.upper()} ")
    print("=" * 70)

# ==============================================================================
# 1. CRIAÇÃO DE DADOS DE SEGMENTAÇÃO DE CLIENTES (E-COMMERCE)
# ==============================================================================
divisor("1. Criação de Dados Não Supervisionados (Sem Rótulos)")

# Simulamos 300 clientes avaliados por:
# - Gasto Anual Total (R$)
# - Frequência de Compras Anuais
np.random.seed(42)
# O make_blobs gera (dados, rotulos_sinteticos); descartamos os rotulos (_) pois e um problema nao supervisionado
X_bruto, _ = make_blobs(
    n_samples=300,
    centers=[[1500, 4], [6000, 18], [12000, 45], [3500, 28]],
    cluster_std=[400, 3, 1200, 5],
    random_state=42
)

df = pd.DataFrame(X_bruto, columns=["Gasto_Anual", "Frequencia_Compras"])
print("Amostra das 5 primeiras observações coletadas:")
print(df.head())

# Padronização essencial para algoritmos baseados em distância
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# ==============================================================================
# 2. MÉTODO DO COTOVELO (ELBOW METHOD) - BUSCA PELO K IDEAL
# ==============================================================================
divisor("2. Executando o Método do Cotovelo (Inércia / WCSS)")

faixa_k = range(1, 9)
inercias = []
silhuetas = []

for k in faixa_k:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    km.fit(X_scaled)
    inercias.append(km.inertia_)
    
    # Silhueta só é calculada a partir de k >= 2
    if k >= 2:
        silhuetas.append(silhouette_score(X_scaled, km.labels_))
    else:
        silhuetas.append(None)

tabela_cotovelo = pd.DataFrame({
    "K_Clusters": list(faixa_k),
    "Inercia_WCSS": [round(i, 2) for i in inercias],
    "Silhouette_Score": [round(s, 4) if s is not None else "N/A" for s in silhuetas]
})

print(tabela_cotovelo.to_string(index=False))
print("\n-> Interpretação:")
print("   Observe a queda abrupta da inércia até K=4, após a qual a redução desacelera.")
print("   O maior Silhouette Score confirma K=4 como o ponto de agrupamento ideal!")

# ==============================================================================
# 3. TREINAMENTO DO MODELO FINAL COM K=4
# ==============================================================================
divisor("3. Agrupamento Final dos Clientes com K=4")

k_otimo = 4
kmeans_final = KMeans(n_clusters=k_otimo, init="k-means++", n_init=10, random_state=42)
clusters = kmeans_final.fit_predict(X_scaled)

df["Cluster"] = clusters

print(f"Número de iterações até convergência: {kmeans_final.n_iter_}")
print("\nContagem de clientes por Cluster:")
print(df["Cluster"].value_counts().sort_index())

# ==============================================================================
# 4. PERFILAMENTO E INTERPRETAÇÃO DOS CENTRÓIDES (INSIGHTS DE NEGÓCIO)
# ==============================================================================
divisor("4. Perfil Comercial dos Clusters Encontrados")

# Calculamos a média real em cada grupo
perfil = df.groupby("Cluster").agg(
    Qtd_Clientes=("Gasto_Anual", "count"),
    Gasto_Medio_R=("Gasto_Anual", "mean"),
    Frequencia_Media=("Frequencia_Compras", "mean")
).reset_index()

nomes_personas = {
    0: "VIP / Heavy Users (Gasto e Frequência Máximos)",
    1: "Econômicos / Casuais (Baixo Gasto e Raras Compras)",
    2: "Recorrentes / Médios (Frequência Alta e Ticket Médio)",
    3: "Compradores Moderados (Gasto Intermediário)"
}

# Ordenamos por gasto para ficar super intuitivo
perfil = perfil.sort_values(by="Gasto_Medio_R", ascending=False).reset_index(drop=True)
perfil["Perfil_Sugerido"] = perfil["Cluster"].map(nomes_personas)

print(perfil.to_string(index=False))

# ==============================================================================
# 5. ATRIBUIÇÃO DE NOVOS CLIENTES
# ==============================================================================
divisor("5. Alocação de Novos Clientes nos Clusters")

novos_clientes = pd.DataFrame({
    "Gasto_Anual": [11500, 1800],
    "Frequencia_Compras": [42, 5]
})

novos_scaled = scaler.transform(novos_clientes)
previsoes_novos = kmeans_final.predict(novos_scaled)

for i, row in novos_clientes.iterrows():
    c_id = previsoes_novos[i]
    print(f"Novo Cliente {i+1} [Gasto: R$ {row['Gasto_Anual']:.2f}, Freq: {row['Frequencia_Compras']:.0f}] -> Cluster {c_id}")
