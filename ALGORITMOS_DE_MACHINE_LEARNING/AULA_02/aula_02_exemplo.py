"""
Aula 02: Teorema de Bayes e o Algoritmo Naive Bayes
Exemplo Prático e Didático em Python

Neste script, você aprenderá:
1. Como instanciar e treinar um classificador GaussianNB (Naive Bayes Gaussiano).
2. Como o algoritmo calcula a probabilidade a priori P(C) de cada classe.
3. Como obter as probabilidades a posteriori P(C|X) usando predict_proba().
4. Como avaliar o desempenho da classificação com Matriz de Confusão e Relatório.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def divisor(titulo: str) -> None:
    """Imprime um separador visual formatado no terminal."""
    print("\n" + "=" * 70)
    print(f" {titulo.upper()} ")
    print("=" * 70)

# ==============================================================================
# 1. CRIAÇÃO DE UM DATASET DIDÁTICO (Diagnóstico de Risco Cardíaco)
# ==============================================================================
divisor("1. Apresentação dos Dados Médicos")

# Variáveis contínuas:
# - Idade (anos)
# - Colesterol_Total (mg/dL)
# - Pressao_Arterial (mmHg)
# Alvo: 0 = Baixo Risco, 1 = Alto Risco

np.random.seed(42)
n_amostras = 200

# Pacientes de Baixo Risco (Classe 0)
idade_baixo = np.random.normal(loc=35, scale=8, size=n_amostras // 2)
colest_baixo = np.random.normal(loc=175, scale=20, size=n_amostras // 2)
pressao_baixo = np.random.normal(loc=115, scale=10, size=n_amostras // 2)
classe_baixo = np.zeros(n_amostras // 2, dtype=int)

# Pacientes de Alto Risco (Classe 1)
idade_alto = np.random.normal(loc=58, scale=9, size=n_amostras // 2)
colest_alto = np.random.normal(loc=240, scale=30, size=n_amostras // 2)
pressao_alto = np.random.normal(loc=145, scale=15, size=n_amostras // 2)
classe_alto = np.ones(n_amostras // 2, dtype=int)

df = pd.DataFrame({
    "Idade": np.concatenate([idade_baixo, idade_alto]),
    "Colesterol": np.concatenate([colest_baixo, colest_alto]),
    "Pressao": np.concatenate([pressao_baixo, pressao_alto]),
    "Risco": np.concatenate([classe_baixo, classe_alto])
})

print("Exemplo das 5 primeiras linhas do conjunto de dados:")
print(df.head())

# ==============================================================================
# 2. DIVISÃO EM TREINO E TESTE
# ==============================================================================
divisor("2. Divisão Treino e Teste (70% / 30%)")

X = df[["Idade", "Colesterol", "Pressao"]]
y = df["Risco"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

print(f"Total de amostras para treino: {len(X_train)}")
print(f"Total de amostras para teste:  {len(X_test)}")

# ==============================================================================
# 3. TREINAMENTO DO NAIVE BAYES GAUSSIANO
# ==============================================================================
divisor("3. Treinamento do Modelo GaussianNB")

modelo_nb = GaussianNB()
modelo_nb.fit(X_train, y_train)

# Probabilidades a Priori P(C) aprendidas pelo modelo no treino
priors = modelo_nb.class_prior_
print(f"Probabilidade a Priori de Baixo Risco P(Classe 0): {priors[0]:.2%}")
print(f"Probabilidade a Priori de Alto Risco P(Classe 1):  {priors[1]:.2%}")

# ==============================================================================
# 4. AVALIAÇÃO DO MODELO NO CONJUNTO DE TESTE
# ==============================================================================
divisor("4. Avaliação de Performance")

y_pred = modelo_nb.predict(X_test)
acuracia = accuracy_score(y_test, y_pred)

print(f"Acurácia Global do Naive Bayes: {acuracia:.2%}\n")
print("Matriz de Confusão:")
print(confusion_matrix(y_test, y_pred))
print("\nRelatório de Classificação Detalhado:")
print(classification_report(y_test, y_pred, target_names=["Baixo Risco", "Alto Risco"]))

# ==============================================================================
# 5. PREVISÃO PROBABILÍSTICA (A POSTERIORI) PARA NOVOS PACIENTES
# ==============================================================================
divisor("5. Predição Probabilística para Novos Pacientes")

novos_pacientes = pd.DataFrame({
    "Idade": [28, 62],
    "Colesterol": [160, 260],
    "Pressao": [110, 150]
})

predicoes = modelo_nb.predict(novos_pacientes)
probabilidades = modelo_nb.predict_proba(novos_pacientes)

for i, paciente in novos_pacientes.iterrows():
    p_baixo = probabilidades[i][0] * 100
    p_alto = probabilidades[i][1] * 100
    resultado = "Baixo Risco" if predicoes[i] == 0 else "Alto Risco"
    print(f"\nPaciente {i+1} [Idade: {paciente['Idade']:.0f}, Colest: {paciente['Colesterol']:.0f}, Pressao: {paciente['Pressao']:.0f}]:")
    print(f"  • Probabilidade Baixo Risco: {p_baixo:5.1f}%")
    print(f"  • Probabilidade Alto Risco:  {p_alto:5.1f}%")
    print(f"  ==> Diagnóstico Final Previsto: {resultado}.")
