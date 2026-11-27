"""
================================================================================
SCRIPT MASTER CONSOLIDADO: ALGORITMOS DE MACHINE LEARNING
================================================================================
Este script unifica e demonstra, de forma prática, fluida e altamente comentada,
todos os principais conceitos e algoritmos estudados ao longo das 8 aulas:

1. AULA 01: Regressão Linear & Correlação de Pearson
2. AULA 02: Teorema de Bayes & Classificador Naive Bayes
3. AULA 03: Redes Bayesianas & Inferência Sob Incerteza (Explaining Away)
4. AULA 04: Árvores de Decisão & Entropia / Impureza de Gini
5. AULA 05: Random Forest & Ensemble Learning (Bootstrap Aggregating)
6. AULA 06: Aprendizado Baseado em Instância (KNN) & Padronização
7. AULA 07: K-Means Clustering & Método do Cotovelo / Silhueta
8. AULA 08: Mineração de Dados & Regras de Associação (Apriori)

Execute este arquivo para uma visão panorâmica e interativa completa do módulo!
================================================================================
"""

import numpy as np
import pandas as pd
from itertools import combinations
from sklearn.linear_model import LinearRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    r2_score, accuracy_score, confusion_matrix, silhouette_score
)

def cabecalho(modulo: str, descricao: str):
    print("\n" + "#" * 80)
    print(f" {modulo.upper()} — {descricao}")
    print("#" * 80)


# ==============================================================================
# MÓDULO 01: REGRESSÃO LINEAR & CORRELAÇÃO DE PEARSON
# ==============================================================================
cabecalho("Módulo 01", "Regressão Linear & Correlação de Pearson")

# Problema: Prever o consumo de combustível (km/l) pelo peso do veículo (toneladas)
pesos = np.array([[1.1], [1.3], [1.5], [1.8], [2.1], [2.4], [2.7], [3.0]])
consumo = np.array([16.5, 15.2, 14.0, 12.5, 11.0, 9.8, 8.5, 7.2])

r_pearson = np.corrcoef(pesos.flatten(), consumo)[0, 1]
reg_linear = LinearRegression().fit(pesos, consumo)
y_pred_reg = reg_linear.predict(pesos)
r2 = r2_score(consumo, y_pred_reg)

print(f"• Coeficiente de Pearson (r): {r_pearson:.4f} (Forte Correlação Negativa)")
print(f"• Equação da Reta: Consumo = {reg_linear.intercept_:.2f} + ({reg_linear.coef_[0]:.2f} * Peso)")
print(f"• R² (Qualidade do Ajuste): {r2 * 100:.2f}% da variação do consumo é explicada pelo peso.")


# ==============================================================================
# MÓDULO 02: NAIVE BAYES GAUSSIANO
# ==============================================================================
cabecalho("Módulo 02", "Naive Bayes e Teorema de Bayes")

# Problema: Classificação médica de risco (Idade, Pressão Arterial) -> 0=Normal, 1=Hipertenso
X_nb = np.array([
    [25, 110], [28, 115], [32, 118], [35, 120],  # Classe 0
    [52, 145], [58, 150], [63, 160], [67, 165]   # Classe 1
])
y_nb = np.array([0, 0, 0, 0, 1, 1, 1, 1])

modelo_nb = GaussianNB().fit(X_nb, y_nb)
novo_paciente = np.array([[45, 138]])
prob_nb = modelo_nb.predict_proba(novo_paciente)[0]
pred_nb = modelo_nb.predict(novo_paciente)[0]

print(f"Novo Paciente: Idade=45 anos, Pressão=138 mmHg")
print(f"• Probabilidade a Posteriori P(Normal):     {prob_nb[0] * 100:.1f}%")
print(f"• Probabilidade a Posteriori P(Hipertenso): {prob_nb[1] * 100:.1f}%")
print(f"• Diagnóstico Naive Bayes: {'Hipertenso' if pred_nb == 1 else 'Normal'}")


# ==============================================================================
# MÓDULO 03: REDES BAYESIANAS & INFERÊNCIA PROBABILÍSTICA
# ==============================================================================
cabecalho("Módulo 03", "Redes Bayesianas & Raciocínio Sob Incerteza")

# Topologia Clássica: Nublado (C) -> [Chuva (R), Regador (S)] -> Grama Molhada (W)
# P(C): 50% nublado
P_C = 0.50
# Probabilidades condicionadas:
P_R_dado_C = {True: 0.80, False: 0.20}
P_S_dado_C = {True: 0.10, False: 0.50}
P_W_dado_SR = {(True, True): 0.99, (True, False): 0.90, (False, True): 0.90, (False, False): 0.00}

# Probabilidade conjunta P(W=True) marginalizando C, S, R:
prob_w_total = 0.0
prob_w_e_r = 0.0
for c in [True, False]:
    p_c = P_C if c else (1 - P_C)
    p_r = P_R_dado_C[c]
    p_s = P_S_dado_C[c]
    for s in [True, False]:
        ps = p_s if s else (1 - p_s)
        for r in [True, False]:
            pr = p_r if r else (1 - p_r)
            pw = P_W_dado_SR[(s, r)]
            conjunta = p_c * ps * pr * pw
            prob_w_total += conjunta
            if r:
                prob_w_e_r += conjunta

p_chuva_dado_molhada = prob_w_e_r / prob_w_total
print(f"• Probabilidade global de a grama estar molhada: {prob_w_total:.2%}")
print(f"• Inferência Diagnóstica: Sabendo que a grama ESTÁ MOLHADA,")
print(f"  a probabilidade de ter CHOVIDO salta para: {p_chuva_dado_molhada:.2%}")


# ==============================================================================
# MÓDULO 04: ÁRVORES DE DECISÃO (DECISION TREES)
# ==============================================================================
cabecalho("Módulo 04", "Árvores de Decisão & Interpretabilidade")

# Problema de Crédito: [Idade, Salário, Score] -> 0 = Recusar, 1 = Aprovar
X_tree = np.array([
    [22, 2000, 400], [25, 2500, 450], [30, 3200, 520],
    [45, 8000, 750], [50, 9500, 800], [55, 12000, 850]
])
y_tree = np.array([0, 0, 0, 1, 1, 1])

arvore = DecisionTreeClassifier(max_depth=2, random_state=42).fit(X_tree, y_tree)
print("Regras Lógicas Aprendidas (If-Then-Else):")
print(export_text(arvore, feature_names=["Idade", "Salario", "Score"]))


# ==============================================================================
# MÓDULO 05: RANDOM FOREST (ENSEMBLE LEARNING)
# ==============================================================================
cabecalho("Módulo 05", "Random Forest & Importância das Características")

floresta = RandomForestClassifier(n_estimators=50, oob_score=True, random_state=42).fit(X_tree, y_tree)
print(f"• Floresta com 50 árvores ajustada com sucesso!")
print(f"• Out-of-Bag (OOB) Score nativo: {floresta.oob_score_:.2%}")
print("• Importância relativa das variáveis no comitê:")
for nome, imp in zip(["Idade", "Salario", "Score"], floresta.feature_importances_):
    print(f"  - {nome:<10}: {imp * 100:5.2f}%")


# ==============================================================================
# MÓDULO 06: K-NEAREST NEIGHBORS (KNN) & PADRONIZAÇÃO
# ==============================================================================
cabecalho("Módulo 06", "K-Nearest Neighbors & Padronização (Scaling)")

# Demonstração: Padronização necessária para o KNN não ser distorcido pelas escalas
scaler = StandardScaler()
X_tree_scaled = scaler.fit_transform(X_tree)

knn = KNeighborsClassifier(n_neighbors=3, metric="euclidean").fit(X_tree_scaled, y_tree)
cliente_teste = scaler.transform([[35, 6000, 680]])
pred_knn = knn.predict(cliente_teste)[0]
distancias, vizinhos = knn.kneighbors(cliente_teste)

print(f"Cliente Teste: [35 anos, R$ 6.000, Score 680]")
print(f"• Decisão do KNN (K=3): {'Crédito Aprovado' if pred_knn == 1 else 'Crédito Recusado'}")
print(f"• Distâncias aos 3 vizinhos mais próximos: {np.round(distancias[0], 3)}")


# ==============================================================================
# MÓDULO 07: K-MEANS CLUSTERING (APRENDIZADO NÃO SUPERVISIONADO)
# ==============================================================================
cabecalho("Módulo 07", "K-Means Clustering & Centróides")

# Agrupando os clientes acima sem fornecer nenhum rótulo (Unsupervised)
kmeans = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=42).fit(X_tree_scaled)
labels = kmeans.labels_
silhueta = silhouette_score(X_tree_scaled, labels)

print(f"• Clientes particionados em 2 clusters homogêneos.")
print(f"• Rótulos atribuídos aos clientes: {labels}")
print(f"• Inércia (WCSS): {kmeans.inertia_:.2f}")
print(f"• Coeficiente de Silhueta: {silhueta:.4f} (Excelente coesão e separação)")


# ==============================================================================
# MÓDULO 08: REGRAS DE ASSOCIAÇÃO & ALGORITMO APRIORI
# ==============================================================================
cabecalho("Módulo 08", "Regras de Associação (Market Basket Analysis)")

# Mini-base de compras no varejo
carrinhos = [
    frozenset(["Pão", "Manteiga", "Café"]),
    frozenset(["Pão", "Manteiga"]),
    frozenset(["Pão", "Café"]),
    frozenset(["Cerveja", "Petisco"]),
    frozenset(["Pão", "Manteiga", "Café", "Leite"]),
]

total_c = len(carrinhos)
# Avaliando a regra: SE Pão e Manteiga -> ENTÃO Café
ant = frozenset(["Pão", "Manteiga"])
cons = frozenset(["Café"])
conjunto = ant | cons

sup_ant = sum(1 for c in carrinhos if ant.issubset(c)) / total_c
sup_cons = sum(1 for c in carrinhos if cons.issubset(c)) / total_c
sup_conj = sum(1 for c in carrinhos if conjunto.issubset(c)) / total_c

confianca = sup_conj / sup_ant
lift = confianca / sup_cons

print(f"Regra Avaliada: SE {list(ant)} -> ENTÃO {list(cons)}")
print(f"• Suporte:   {sup_conj:.2%} (Aparece em {int(sup_conj * total_c)} de {total_c} carrinhos)")
print(f"• Confiança: {confianca:.2%} dos compradores de Pão e Manteiga também levam Café")
print(f"• Lift:      {lift:.2f}x (Associação positiva expressiva!)")

print("\n" + "=" * 80)
print(" SUCESSO: Todos os módulos de Machine Learning executados harmoniosamente!")
print("=" * 80)
