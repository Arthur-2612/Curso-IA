"""
Aula 01: Engenharia de Atributos, PCA e Seleção de Atributos
Exemplo Prático e Didático em Python (Com a Base Real credit_simple.csv!)

Neste script, você aprenderá:
1. Pré-processamento: tratamento de valores faltantes (mediana/moda) e outliers (regra 3-sigma).
2. Geração de características: Binning categórico ("outros") e decomposição de datas.
3. Redução de dimensionalidade com PCA (fit no treino, transform no teste).
4. Seleção de atributos estatística com ANOVA (f_classif) e Qui-Quadrado (chi2).
"""

import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, chi2, f_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def divisor(titulo: str) -> None:
    print("\n" + "=" * 72)
    print(f" {titulo.upper()} ")
    print("=" * 72)


# ==============================================================================
# 1. ENGENHARIA DE ATRIBUTOS NA BASE REAL credit_simple.csv (Slide 1.1)
# ==============================================================================
divisor("1. Pré-processamento, Binning e Decomposição de Datas")

caminho_credito = os.path.join(os.path.dirname(__file__), "credit_simple.csv")
df = pd.read_csv(caminho_credito, sep=";")
print(f"Base carregada: {df.shape[0]} linhas x {df.shape[1]} colunas")

# 1.1 Valores faltantes (numéricos -> mediana | categóricos -> moda)
nulos_antes = df.isna().sum()
print("\nValores faltantes antes do tratamento:")
print(nulos_antes[nulos_antes > 0].to_string() if (nulos_antes > 0).any() else "  Nenhum nulo encontrado.")

for col in df.select_dtypes(include=[np.number]).columns:
    if df[col].isna().any():
        df[col] = df[col].fillna(df[col].median())

for col in df.select_dtypes(include=["object", "string"]).columns:
    if df[col].isna().any():
        df[col] = df[col].fillna(df[col].mode()[0])

# 1.2 Outliers (Regra dos 3 desvios padrão em SALDO_ATUAL)
media_saldo = df["SALDO_ATUAL"].mean()
desvio_saldo = df["SALDO_ATUAL"].std()
limite_sup = media_saldo + 3 * desvio_saldo
qtd_outliers = (df["SALDO_ATUAL"] > limite_sup).sum()
print(f"\nRegra 3-Sigma em SALDO_ATUAL (limite = {limite_sup:.2f}): {qtd_outliers} outliers detectados.")
df.loc[df["SALDO_ATUAL"] > limite_sup, "SALDO_ATUAL"] = df["SALDO_ATUAL"].median()

# 1.3 Binning categórico: agrupar categorias raras de PROPOSITO em "outros"
freq_prop = df["PROPOSITO"].value_counts()
categorias_raras = freq_prop[freq_prop < 55].index.tolist()
df["PROPOSITO_BIN"] = df["PROPOSITO"].replace(categorias_raras, "outros")
print("\nDistribuição de PROPOSITO após Binning ('outros'):")
print(df["PROPOSITO_BIN"].value_counts().to_string())

# 1.4 Decomposição de Datas (Ano, Mês e Dia da Semana)
datas = pd.to_datetime(df["DATA"], format="%d/%m/%Y", errors="coerce")
df["ANO"] = datas.dt.year
df["MES"] = datas.dt.month
df["DIA_SEMANA"] = datas.dt.day_of_week
print("\nAmostra das novas features de data:")
print(df[["DATA", "ANO", "MES", "DIA_SEMANA"]].head(5).to_string(index=False))

# ==============================================================================
# 2. REDUÇÃO DE DIMENSIONALIDADE COM PCA (Slide 1.6)
# ==============================================================================
divisor("2. PCA: Redução de Dimensionalidade sem Data Leakage")

wine = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    wine.data, wine.target, test_size=0.3, random_state=42, stratify=wine.target
)

scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)

# Reduzindo de 13 atributos originais para 4 componentes principais
pca = PCA(n_components=4, random_state=42)
X_train_pca = pca.fit_transform(X_train_std)
X_test_pca = pca.transform(X_test_std)

var_explicada = pca.explained_variance_ratio_
print(f"Atributos originais: {X_train.shape[1]} -> Componentes PCA: {X_train_pca.shape[1]}")
print(f"Variância explicada por componente: {np.round(var_explicada * 100, 2)}%")
print(f"Variância total preservada:         {var_explicada.sum() * 100:.2f}%")

clf_orig = RandomForestClassifier(random_state=42).fit(X_train_std, y_train)
clf_pca = RandomForestClassifier(random_state=42).fit(X_train_pca, y_train)
print(f"• Acurácia com 13 atributos originais: {accuracy_score(y_test, clf_orig.predict(X_test_std)):.2%}")
print(f"• Acurácia com  4 componentes PCA:     {accuracy_score(y_test, clf_pca.predict(X_test_pca)):.2%}")

# ==============================================================================
# 3. SELEÇÃO DE ATRIBUTOS: ANOVA (F-Test) E QUI-QUADRADO (Slide 1.8)
# ==============================================================================
divisor("3. Seleção de Atributos Estatística (ANOVA e Qui-Quadrado)")

# 3.1 ANOVA (f_classif) para atributos numéricos
seletor_anova = SelectKBest(score_func=f_classif, k=5).fit(X_train, y_train)
scores_anova = pd.Series(seletor_anova.scores_, index=wine.feature_names).sort_values(ascending=False)
print("Top 5 atributos segundo ANOVA (Teste F):")
for nome, valor in scores_anova.head(5).items():
    print(f"  • {nome:<30} | F-score = {valor:8.2f}")

# 3.2 Qui-Quadrado (chi2) requer valores não negativos (MinMaxScaler)
X_train_mm = MinMaxScaler().fit_transform(X_train)
seletor_chi2 = SelectKBest(score_func=chi2, k=5).fit(X_train_mm, y_train)
scores_chi2 = pd.Series(seletor_chi2.scores_, index=wine.feature_names).sort_values(ascending=False)
print("\nTop 5 atributos segundo Qui-Quadrado (Chi2):")
for nome, valor in scores_chi2.head(5).items():
    print(f"  • {nome:<30} | Chi2    = {valor:8.2f}")

# Fim da demonstração de Engenharia de Atributos, PCA e Seleção Estatística.
