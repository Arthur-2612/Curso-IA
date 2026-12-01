"""
Aula 04: Árvores de Decisão (Decision Trees)
Exemplo Prático e Didático em Python

Neste script, você aprenderá:
1. Como treinar uma Árvore de Decisão com Scikit-Learn.
2. Como inspecionar as regras lógicas geradas (export_text).
3. Como analisar a Importância das Características (Feature Importances).
4. O impacto do hiperparâmetro 'max_depth' para prevenir o Overfitting.
"""

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, classification_report

def divisor(titulo: str):
    print("\n" + "=" * 70)
    print(f" {titulo.upper()} ")
    print("=" * 70)

# ==============================================================================
# 1. CARREGAMENTO DOS DADOS (Dataset Clássico Iris)
# ==============================================================================
divisor("1. Carregamento dos Dados Iris")

iris = load_iris(as_frame=True)
df = iris.frame

print("Nomes das Características (Features):", iris.feature_names)
print("Nomes das Classes Alvo:", list(iris.target_names))
print("\nPrimeiras 5 amostras:")
print(df.head())

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# ==============================================================================
# 2. TREINAMENTO DA ÁRVORE DE DECISÃO REGULARIZADA (max_depth=3)
# ==============================================================================
divisor("2. Treinamento da Árvore de Decisão (Gini, max_depth=3)")

# Usamos max_depth=3 para manter a árvore concisa e evitar memorização (overfitting)
# O parâmetro random_state=42 fixa a semente pseudo-aleatória, garantindo 100% de reproducibilidade dos resultados
arvore = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    min_samples_split=4,
    random_state=42
)
arvore.fit(X_train, y_train)

print(f"Profundidade real atingida pela árvore: {arvore.get_depth()}")
print(f"Número total de folhas (nós terminais):   {arvore.get_n_leaves()}")

# ==============================================================================
# 3. EXTRAÇÃO DAS REGRAS LÓGICAS TEXTUAIS (TRANSPARÊNCIA TOTAL)
# ==============================================================================
divisor("3. Regras Lógicas Aprendidas pela Árvore")

regras_texto = export_text(arvore, feature_names=list(iris.feature_names))
print(regras_texto)

# ==============================================================================
# 4. AVALIAÇÃO DE PERFORMANCE NO CONJUNTO DE TESTE
# ==============================================================================
divisor("4. Avaliação de Performance no Teste")

y_pred = arvore.predict(X_test)
acuracia = accuracy_score(y_test, y_pred)

print(f"Acurácia no Teste: {acuracia:.2%}\n")
print("Relatório de Classificação Detalhado:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# ==============================================================================
# 5. IMPORTÂNCIA DAS CARACTERÍSTICAS (FEATURE IMPORTANCE)
# ==============================================================================
divisor("5. Importância das Características Calculada pela Árvore")

df_importancia = pd.DataFrame({
    "Característica": iris.feature_names,
    "Importância (%)": arvore.feature_importances_ * 100
}).sort_values(by="Importância (%)", ascending=False)

print(df_importancia.to_string(index=False))
print("\n-> Conclusão:")
print("   As características relacionadas à Pétala (petal length e petal width)")
print("   possuem poder discriminatório muito superior às sépalas!")

# ==============================================================================
# 6. DEMONSTRAÇÃO DO EFEITO OVERFITTING (SEM CONTROLE DE PROFUNDIDADE)
# ==============================================================================
divisor("6. Comparação: Árvore Sem Limite (max_depth=None)")

arvore_livre = DecisionTreeClassifier(criterion="gini", max_depth=None, random_state=42)
arvore_livre.fit(X_train, y_train)

acc_treino_livre = accuracy_score(y_train, arvore_livre.predict(X_train))
acc_teste_livre = accuracy_score(y_test, arvore_livre.predict(X_test))

print(f"Árvore Sem Limite -> Profundidade: {arvore_livre.get_depth()}")
print(f"  • Acurácia Treino: {acc_treino_livre:.2%} (memorizou 100% dos dados)")
print(f"  • Acurácia Teste:  {acc_teste_livre:.2%}")
print("\n-> Moral: Limitar a profundidade (regularização) produz modelos mais generalistas e estáveis!")

# ==============================================================================
# 7. PREDIÇÃO PARA UMA NOVA FLOR NUNCA VISTA
# ==============================================================================
divisor("7. Classificação de Nova Amostra")
nova_flor = [[5.1, 3.5, 1.4, 0.2]]  # Medidas típicas de uma Iris Setosa
classe_predita = arvore.predict(nova_flor)[0]
print(f"Medidas fornecidas: {nova_flor[0]}")
print(f"Espécie prevista pela árvore: {iris.target_names[classe_predita].upper()}")
