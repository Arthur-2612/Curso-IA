"""
Aula 05: Random Forest e Aprendizado em Grupo (Ensemble Learning)
Exemplo Prático e Didático em Python

Neste script, você aprenderá:
1. Como instanciar e treinar uma Random Forest (Florestas Aleatórias).
2. Como funciona o erro nativo Out-of-Bag (OOB Score).
3. Como comparar o desempenho de uma única Árvore vs. Random Forest.
4. Como extrair a Importância das Características (MDI - Mean Decrease Impurity).
"""

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def divisor(titulo: str):
    print("\n" + "=" * 70)
    print(f" {titulo.upper()} ")
    print("=" * 70)

# ==============================================================================
# 1. GERAÇÃO DE DATASET SINTÉTICO DESAFIADOR COM RUÍDO
# ==============================================================================
divisor("1. Criação do Conjunto de Dados com Ruído")

# Geramos 1.000 amostras com 10 variáveis (5 informativas, 3 redundantes, 2 ruídos)
X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=5,
    n_redundant=3,
    n_classes=2,
    flip_y=0.10,        # 10% de ruído nos rótulos para testar robustez
    random_state=42
)

feature_names = [f"Feature_{i+1:02d}" for i in range(10)]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

print(f"Número de amostras de Treino: {X_train.shape[0]}")
print(f"Número de amostras de Teste:  {X_test.shape[0]}")
print(f"Número de Características:    {X_train.shape[1]}")

# ==============================================================================
# 2. MODELO 1: UMA ÚNICA ÁRVORE DE DECISÃO ISOLADA
# ==============================================================================
divisor("2. Desempenho de uma Única Árvore de Decisão")

modelo_arvore = DecisionTreeClassifier(random_state=42)
modelo_arvore.fit(X_train, y_train)

acc_treino_arvore = accuracy_score(y_train, modelo_arvore.predict(X_train))
acc_teste_arvore = accuracy_score(y_test, modelo_arvore.predict(X_test))

print(f"Árvore Única -> Acurácia no Treino: {acc_treino_arvore:.2%}")
print(f"Árvore Única -> Acurácia no Teste:  {acc_teste_arvore:.2%}")

# ==============================================================================
# 3. MODELO 2: RANDOM FOREST (COMITÊ DE 100 ÁRVORES)
# ==============================================================================
divisor("3. Desempenho do Random Forest (100 Árvores + OOB Score)")

# Hiperparâmetros-chave:
# - n_estimators=100: comitê formado por 100 árvores independentes
# - max_features='sqrt': a cada nó, testa apenas raiz(10) ~ 3 features aleatórias
# - oob_score=True: calcula a validação nativa com dados que ficaram de fora
# - n_jobs=-1: treina usando todos os núcleos da CPU em paralelo
modelo_rf = RandomForestClassifier(
    n_estimators=100,
    max_features="sqrt",
    oob_score=True,
    random_state=42,
    n_jobs=-1
)
modelo_rf.fit(X_train, y_train)

acc_treino_rf = accuracy_score(y_train, modelo_rf.predict(X_train))
acc_teste_rf = accuracy_score(y_test, modelo_rf.predict(X_test))
oob_score = modelo_rf.oob_score_

print(f"Random Forest -> Acurácia no Treino: {acc_treino_rf:.2%}")
print(f"Random Forest -> Acurácia no Teste:  {acc_teste_rf:.2%}")
print(f"Random Forest -> OOB Score (Nativo): {oob_score:.2%}")

# ==============================================================================
# 4. COMPARAÇÃO DIRETA: ÁRVORE VS. RANDOM FOREST
# ==============================================================================
divisor("4. Comparação: Árvore Única vs. Random Forest")

diferenca = (acc_teste_rf - acc_teste_arvore) * 100
print(f"• Acurácia Teste (Árvore Única):  {acc_teste_arvore:.2%}")
print(f"• Acurácia Teste (Random Forest): {acc_teste_rf:.2%}")
print(f"• Ganho de Performance do Ensemble: +{diferenca:.2f} pontos percentuais!")
print("\n-> Por que isso acontece?")
print("   O Random Forest reduz dramaticamente a variância individual das árvores,")
print("   tornando as previsões imunes ao ruído através do voto majoritário.")

# ==============================================================================
# 5. IMPORTÂNCIA DAS CARACTERÍSTICAS (FEATURE IMPORTANCE)
# ==============================================================================
divisor("5. Importância das Características (MDI)")

df_importancia = pd.DataFrame({
    "Característica": feature_names,
    "Importância (%)": modelo_rf.feature_importances_ * 100
}).sort_values(by="Importância (%)", ascending=False)

print(df_importancia.to_string(index=False))
