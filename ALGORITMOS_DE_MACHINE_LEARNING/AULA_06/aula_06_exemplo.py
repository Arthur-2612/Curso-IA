"""
Aula 06: Aprendizado Baseado em Instância & K-Nearest Neighbors (KNN)
Exemplo Prático e Didático em Python

Neste script, você aprenderá:
1. Como instanciar e utilizar o classificador KNeighborsClassifier.
2. A importância CRÍTICA da Padronização das Características (StandardScaler).
3. O que acontece quando os dados NÃO são padronizados vs. quando SÃO padronizados.
4. Como encontrar o valor ótimo de K e inspecionar os vizinhos mais próximos.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

def divisor(titulo: str):
    print("\n" + "=" * 70)
    print(f" {titulo.upper()} ")
    print("=" * 70)

# ==============================================================================
# 1. CRIAÇÃO DE DADOS COM ESCALAS DISCREPANTES (Idade vs. Salário Anual)
# ==============================================================================
divisor("1. Apresentação dos Dados com Escalas Muito Diferentes")

# Idade varia de 20 a 60 (escala de dezenas)
# Salario varia de 20.000 a 120.000 (escala de centenas de milhares)
# Compra: 1 = Comprou Produto Premium, 0 = Não Comprou

np.random.seed(42)
n = 300

idades = np.random.uniform(20, 60, size=n)
salarios = np.random.uniform(25000, 120000, size=n)

# Regra oculta do negócio: compram pessoas mais velhas ou com maior poder aquisitivo
prob_compra = 1 / (1 + np.exp(-(0.08 * (idades - 40) + 0.00006 * (salarios - 60000))))
compras = (prob_compra > 0.5).astype(int)

df = pd.DataFrame({
    "Idade": idades,
    "Salario": salarios,
    "Comprou_Premium": compras
})

print("Exemplo de 5 clientes:")
print(df.head())
print("\nEstatísticas Descritivas (Note a discrepância brutal de escalas!):")
print(df.describe()[["Idade", "Salario"]])

# ==============================================================================
# 2. DIVISÃO EM TREINO E TESTE
# ==============================================================================
X = df[["Idade", "Salario"]]
y = df["Comprou_Premium"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# ==============================================================================
# 3. EXPERIMENTO 1: KNN SEM PADRONIZAÇÃO (ERRO COMUM DE INICIANTES)
# ==============================================================================
divisor("2. Experimento 1: KNN Sem Padronização dos Dados")

knn_sem_escala = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
knn_sem_escala.fit(X_train, y_train)

acc_sem_escala = accuracy_score(y_test, knn_sem_escala.predict(X_test))
print(f"Acurácia do KNN Sem Padronização: {acc_sem_escala:.2%}")
print("-> Explicação: Como o Salário está na casa dos milhares, ele 'engoliu' a Idade!")
print("   A distância euclidiana ignorou completamente a idade dos clientes.")

# ==============================================================================
# 4. EXPERIMENTO 2: KNN COM PADRONIZAÇÃO (BOA PRÁTICA MANDATÓRIA)
# ==============================================================================
divisor("3. Experimento 2: KNN Com StandardScaler (Média 0, Desvio 1)")

scaler = StandardScaler()
# Ajustamos o scaler APENAS no treino para evitar vazamento de dados (data leakage)
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn_com_escala = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
knn_com_escala.fit(X_train_scaled, y_train)

acc_com_escala = accuracy_score(y_test, knn_com_escala.predict(X_test_scaled))
print(f"Acurácia do KNN Com Padronização: {acc_com_escala:.2%}")
ganho = (acc_com_escala - acc_sem_escala) * 100
print(f"• Ganho de performance apenas padronizando: +{ganho:.2f} pontos percentuais!")

# ==============================================================================
# 5. OTIMIZAÇÃO DO VALOR DE K
# ==============================================================================
divisor("4. Busca pelo Melhor Valor de K")

valores_k = [1, 3, 5, 7, 9, 11, 15, 21]
resultados_k = []

for k in valores_k:
    modelo_temp = KNeighborsClassifier(n_neighbors=k)
    modelo_temp.fit(X_train_scaled, y_train)
    acc = accuracy_score(y_test, modelo_temp.predict(X_test_scaled))
    resultados_k.append({"K": k, "Acuracia_Teste": acc})

df_k = pd.DataFrame(resultados_k)
print(df_k.to_string(index=False))

# ==============================================================================
# 6. INSPEÇÃO DOS VIZINHOS MAIS PRÓXIMOS (KNEIGHBORS)
# ==============================================================================
divisor("5. Inspeção de Vizinhos Próximos para um Novo Cliente")

novo_cliente = pd.DataFrame({"Idade": [48], "Salario": [78000]})
novo_cliente_scaled = scaler.transform(novo_cliente)

distancias, indices = knn_com_escala.kneighbors(novo_cliente_scaled)

print(f"Novo Cliente: Idade=48 anos, Salário=R$ 78.000")
previsao = knn_com_escala.predict(novo_cliente_scaled)[0]
print(f"Predição do Modelo: {'Comprou Premium' if previsao == 1 else 'Não Comprou'}")
print("\nOs 5 vizinhos mais próximos no histórico:")
for rank, (dist, idx) in enumerate(zip(distancias[0], indices[0]), start=1):
    vizinho = X_train.iloc[idx]
    rotulo = y_train.iloc[idx]
    print(f"  {rank}º Vizinho -> Idade: {vizinho['Idade']:2.0f} anos | Salário: R$ {vizinho['Salario']:8.2f} | Classe: {rotulo} | Distância: {dist:.4f}")
