"""
Aula 03: Tarefas de Machine Learning
Exemplo Prático e Didático em Python

Este script demonstra e compara em código as 4 principais tarefas de Machine Learning:
1. Classificação (Supervisionada - Saída Discreta/Categórica)
2. Regressão (Supervisionada - Saída Numérica Contínua)
3. Agrupamento / Clustering (Não Supervisionada - Descoberta de Grupos sem Rótulo)
4. Regras de Associação (Não Supervisionada - Afinidade e Co-ocorrência de Itens)
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.cluster import KMeans

def cabecalho(titulo: str):
    print("\n" + "=" * 75)
    print(f" {titulo.upper()} ")
    print("=" * 75)

# ==============================================================================
# TAREFA 1: CLASSIFICAÇÃO (SUPERVISIONADA - CATEGÓRICA)
# ==============================================================================
cabecalho("1. Tarefa de Classificação (Supervisionada)")
print("Pergunta de Negócio: 'Este cliente vai cancelar o plano (Churn)? Sim ou Não?'")

X_class = np.array([[10], [25], [45], [5], [60], [12]])  # Dias sem usar o app
y_class = np.array([0, 1, 1, 0, 1, 0])                     # 0 = Ativo, 1 = Cancelou

clf = LogisticRegression()
clf.fit(X_class, y_class)

novo_cliente = np.array([[30]])
pred_class = clf.predict(novo_cliente)[0]
print(f"• Entrada: Cliente sem usar o app há {novo_cliente[0][0]} dias.")
print(f"• Previsão: {'Cancelamento Previsto (1)' if pred_class == 1 else 'Cliente Ativo (0)'}")

# ==============================================================================
# TAREFA 2: REGRESSÃO (SUPERVISIONADA - CONTÍNUA)
# ==============================================================================
cabecalho("2. Tarefa de Regressão (Supervisionada)")
print("Pergunta de Negócio: 'Qual será o faturamento estimado de uma loja em R$?'")

X_reg = np.array([[50], [100], [150], [200], [250]])  # Área da loja em m²
y_reg = np.array([12000, 23000, 34000, 46000, 58000]) # Faturamento em R$

reg = LinearRegression()
reg.fit(X_reg, y_reg)

nova_loja = np.array([[180]])
pred_reg = reg.predict(nova_loja)[0]
print(f"• Entrada: Nova loja com {nova_loja[0][0]} m².")
print(f"• Previsão: Faturamento estimado de R$ {pred_reg:,.2f}")

# ==============================================================================
# TAREFA 3: AGRUPAMENTO / CLUSTERING (NÃO SUPERVISIONADA)
# ==============================================================================
cabecalho("3. Tarefa de Agrupamento / Clustering (Não Supervisionada)")
print("Pergunta de Negócio: 'Quais perfis de comportamento existem entre nossos clientes?'")
print("(Nota: NÃO existe rótulo 'y', o algoritmo descobre sozinho!)")

X_cluster = np.array([
    [18, 1200], [20, 1500], [22, 1800],  # Jovens com renda menor
    [45, 8000], [50, 9500], [48, 8900]   # Adultos com renda maior
])

kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
grupos = kmeans.fit_predict(X_cluster)

for i, (dado, grupo) in enumerate(zip(X_cluster, grupos)):
    print(f"• Cliente {i+1} (Idade: {dado[0]}, Renda: R${dado[1]}) -> Associado ao Grupo {grupo}")

# ==============================================================================
# TAREFA 4: REGRAS DE ASSOCIAÇÃO (NÃO SUPERVISIONADA)
# ==============================================================================
cabecalho("4. Regras de Associação (Não Supervisionada)")
print("Pergunta de Negócio: 'Quais itens são comprados juntos com frequência?'")

cesta = [
    {"cafe", "pao"},
    {"cafe", "pao", "manteiga"},
    {"cerveja", "carne"},
    {"cafe", "pao"}
]

total = len(cesta)
cafe_e_pao = sum(1 for c in cesta if {"cafe", "pao"}.issubset(c))
suporte = cafe_e_pao / total
print(f"• Transações analisadas: {total}")
print(f"• Co-ocorrência {{Café, Pão}}: {cafe_e_pao} vezes (Suporte: {suporte*100:.0f}%)")
print("• Regra inferida: Quem compra Café tende fortemente a comprar Pão!")

print("\n" + "=" * 75)
print(" GUIA RÁPIDO PARA IDENTIFICAR A TAREFA DE ML: ")
print(" 1. Tem rótulo/resposta histórica (y)? ")
print("    - SIM -> Aprendizado Supervisionado:")
print("             • Resposta é classe/categoria? -> CLASSIFICAÇÃO")
print("             • Resposta é número contínuo?  -> REGRESSÃO")
print("    - NÃO -> Aprendizado Não Supervisionado:")
print("             • Quer agrupar entidades similares? -> CLUSTERING")
print("             • Quer achar regras de afinidade?   -> REGRAS DE ASSOCIAÇÃO")
print("=" * 75)

if __name__ == "__main__":
    pass
