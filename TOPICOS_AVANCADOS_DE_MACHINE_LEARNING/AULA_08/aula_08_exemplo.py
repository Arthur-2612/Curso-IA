"""
Aula 08: AutoML e Tuning de Modelos
Exemplo Prático e Didático em Python (Com a Base Real Churn_treino.csv!)

Neste script, você aprenderá:
1. Simulação financeira dos slides: impacto de reduzir Falsos Positivos em apenas 0,5%.
2. Explosão combinatória do Espaço de Busca (1.220.500 combinações vs. poda de 90%).
3. Comparação prática na base real Churn_treino.csv entre:
   - Modelo Baseline (hiperparâmetros default)
   - Grid Search (busca exaustiva na grade)
   - Random Search (busca aleatória com orçamento limitado)
   - Estratégia Multi-Fidelity (avaliação rápida em subconjunto de dados antes do treino completo)
"""

import os
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split


def divisor(titulo: str) -> None:
    print("\n" + "=" * 72)
    print(f" {titulo.upper()} ")
    print("=" * 72)


# ==============================================================================
# 1. SIMULAÇÃO DOS SLIDES: IMPACTO DO TUNING E ESPAÇO DE BUSCA (Slides 8.1 / 8.2)
# ==============================================================================
divisor("1. Impacto Financeiro do Tuning e Tamanho do Espaço de Busca")

transacoes_dia = 10_000
valor_medio = 100.0
perda_fp_antes = transacoes_dia * 0.01 * valor_medio * 30   # 1.0% FP
perda_fp_depois = transacoes_dia * 0.005 * valor_medio * 30 # 0.5% FP
perda_fn = transacoes_dia * 0.005 * valor_medio * 30        # 0.5% FN

print(f"• Perda mensal antes do tuning (FP=1.0%, FN=0.5%):  R$ {perda_fp_antes + perda_fn:>10,.2f}")
print(f"• Perda mensal após tuning    (FP=0.5%, FN=0.5%):  R$ {perda_fp_depois + perda_fn:>10,.2f}")
print(f"• Economia mensal gerada por 0,5% de ganho:         R$ {perda_fp_antes - perda_fp_depois:>10,.2f}")

espaco_total = (10 * 20 * 100) + (100 * 5) + (10 * 2 * 1000 * 20 * 3)
espaco_podado = (10 * 5) + (10 * 2 * 100 * 20 * 3)
reducao = (1 - espaco_podado / espaco_total) * 100
print(f"\n• Espaço de Busca Original: {espaco_total:,} combinações (~{espaco_total / (60*24*365):.1f} anos a 1 min/treino)")
print(f"• Espaço após Poda (AutoML): {espaco_podado:,} combinações (redução de {reducao:.1f}%)")

# ==============================================================================
# 2. TUNING PRÁTICO NA BASE REAL Churn_treino.csv
# ==============================================================================
divisor("2. Grid Search vs. Random Search vs. Multi-Fidelity (Churn_treino.csv)")

caminho_churn = os.path.join(os.path.dirname(__file__), "Churn_treino.csv")
df = pd.read_csv(caminho_churn, sep=";").head(2500)

y = df["Exited"].values
X = pd.get_dummies(df.drop(columns=["Exited"]), drop_first=True).values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 2.1 Baseline (default)
t0 = time.perf_counter()
base = RandomForestClassifier(random_state=42).fit(X_train, y_train)
t_base = time.perf_counter() - t0
auc_base = roc_auc_score(y_test, base.predict_proba(X_test)[:, 1])
f1_base = f1_score(y_test, base.predict(X_test))

# 2.2 Grid Search (testa todas as 12 combinações da grade)
grade = {
    "n_estimators": [40, 80],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 10],
}
t0 = time.perf_counter()
grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid=grade,
    scoring="roc_auc",
    cv=3,
    n_jobs=-1,
).fit(X_train, y_train)
t_grid = time.perf_counter() - t0
auc_grid = roc_auc_score(y_test, grid.best_estimator_.predict_proba(X_test)[:, 1])
f1_grid = f1_score(y_test, grid.best_estimator_.predict(X_test))

# 2.3 Random Search (amostra apenas 6 combinações aleatórias)
t0 = time.perf_counter()
rand = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_distributions={
        "n_estimators": [30, 50, 80, 100],
        "max_depth": [4, 6, 8, 12, None],
        "min_samples_split": [2, 5, 10, 20],
    },
    n_iter=6,
    scoring="roc_auc",
    cv=3,
    random_state=42,
    n_jobs=-1,
).fit(X_train, y_train)
t_rand = time.perf_counter() - t0
auc_rand = roc_auc_score(y_test, rand.best_estimator_.predict_proba(X_test)[:, 1])
f1_rand = f1_score(y_test, rand.best_estimator_.predict(X_test))

# 2.4 Multi-Fidelity (busca rápida em 35% dos dados + treino final do vencedor em 100%)
t0 = time.perf_counter()
X_sub, _, y_sub, _ = train_test_split(X_train, y_train, train_size=0.35, random_state=42, stratify=y_train)
mf_search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_distributions=grade,
    n_iter=6,
    scoring="roc_auc",
    cv=2,
    random_state=42,
    n_jobs=-1,
).fit(X_sub, y_sub)
melhor_mf = RandomForestClassifier(random_state=42, **mf_search.best_params_).fit(X_train, y_train)
t_mf = time.perf_counter() - t0
auc_mf = roc_auc_score(y_test, melhor_mf.predict_proba(X_test)[:, 1])
f1_mf = f1_score(y_test, melhor_mf.predict(X_test))

print(f"{'Estratégia':<24} | {'ROC-AUC':>8} | {'F1-Score':>9} | {'Tempo (s)':>10}")
print("-" * 60)
print(f"{'1. Baseline (Default)':<24} | {auc_base:8.4f} | {f1_base:9.4f} | {t_base:10.3f}")
print(f"{'2. Grid Search (12x)':<24} | {auc_grid:8.4f} | {f1_grid:9.4f} | {t_grid:10.3f}")
print(f"{'3. Random Search (6x)':<24} | {auc_rand:8.4f} | {f1_rand:9.4f} | {t_rand:10.3f}")
print(f"{'4. Multi-Fidelity (35%)':<24} | {auc_mf:8.4f} | {f1_mf:9.4f} | {t_mf:10.3f}")
print(f"\n🌟 Melhores hiperparâmetros (GridSearch): {grid.best_params_}")
