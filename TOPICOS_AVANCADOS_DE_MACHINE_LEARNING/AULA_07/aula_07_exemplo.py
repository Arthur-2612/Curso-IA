"""
Aula 07: Datasets Desbalanceados
Exemplo Prático e Didático em Python (Com a Base Real insurance.csv!)

Neste script, você aprenderá:
1. Como inspecionar o desbalanceamento severo na base real insurance.csv (variável Accident).
2. Por que a Acurácia engana e por que Recall / F1-Score da classe minoritária são essenciais.
3. Comparação prática entre 4 estratégias vistas nos slides:
   - Baseline (sem tratamento)
   - Penalização de erros (class_weight="balanced")
   - Undersampling aleatório (exclusão de registros da classe majoritária)
   - SMOTE didático (geração sintética via vizinhos mais próximos apenas no treino!)
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OrdinalEncoder


def divisor(titulo: str) -> None:
    print("\n" + "=" * 72)
    print(f" {titulo.upper()} ")
    print("=" * 72)


def smote_didatico(X: np.ndarray, y: np.ndarray, k_neighbors: int = 5, seed: int = 42):
    """Implementação didática do SMOTE (interpolação entre vizinhos da classe minoritária)."""
    rng = np.random.default_rng(seed)
    X_min = X[y == 1]
    X_maj = X[y == 0]
    n_gerar = len(X_maj) - len(X_min)
    if n_gerar <= 0:
        return X, y

    nn = NearestNeighbors(n_neighbors=min(k_neighbors + 1, len(X_min))).fit(X_min)
    _, indices = nn.kneighbors(X_min)

    sinteticos = []
    for _ in range(n_gerar):
        i = int(rng.integers(0, len(X_min)))
        vizinho_idx = int(rng.choice(indices[i, 1:]))
        lam = float(rng.uniform(0.0, 1.0))
        ponto_novo = X_min[i] + lam * (X_min[vizinho_idx] - X_min[i])
        sinteticos.append(ponto_novo)

    X_res = np.vstack([X, np.array(sinteticos)])
    y_res = np.concatenate([y, np.ones(n_gerar, dtype=int)])
    return X_res, y_res


# ==============================================================================
# 1. CARREGAMENTO E DIAGNÓSTICO DE DESBALANCEAMENTO (insurance.csv)
# ==============================================================================
divisor("1. Diagnóstico de Desbalanceamento na Base insurance.csv")

caminho_ins = os.path.join(os.path.dirname(__file__), "insurance.csv")
df = pd.read_csv(caminho_ins, index_col=0).head(5000)

# Classe alvo binária desbalanceada: Acidente "Severe" (1) vs. Demais (0)
y = (df["Accident"] == "Severe").astype(int).values
X_raw = df.drop(columns=["Accident", "ThisCarDam"]).astype(str)
X = OrdinalEncoder().fit_transform(X_raw)

qtd_0, qtd_1 = int(np.sum(y == 0)), int(np.sum(y == 1))
print(f"Amostras analisadas: {len(y)} | Classe 0 (Normal): {qtd_0} ({qtd_0/len(y):.1%}) | Classe 1 (Grave): {qtd_1} ({qtd_1/len(y):.1%})")

# Separação estratificada ANTES de qualquer balanceamento (evita Data Leakage!)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# ==============================================================================
# 2. COMPARAÇÃO DAS ESTRATÉGIAS DE BALANCEAMENTO
# ==============================================================================
divisor("2. Comparação de Estratégias no Conjunto de Teste Real")

resultados = []

def avaliar(nome: str, modelo, X_tr, y_tr):
    modelo.fit(X_tr, y_tr)
    y_pred = modelo.predict(X_test)
    resultados.append({
        "Estratégia": nome,
        "Acurácia": accuracy_score(y_test, y_pred),
        "Precision (1)": precision_score(y_test, y_pred, zero_division=0),
        "Recall (1)": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score (1)": f1_score(y_test, y_pred, zero_division=0),
    })

# 2.1 Baseline (sem tratamento)
avaliar("1. Baseline (Original)", RandomForestClassifier(n_estimators=60, random_state=42), X_train, y_train)

# 2.2 Penalização de erro na classe minoritária
avaliar("2. class_weight='balanced'", RandomForestClassifier(n_estimators=60, class_weight="balanced", random_state=42), X_train, y_train)

# 2.3 Undersampling aleatório (reduz classe majoritária no treino)
rng = np.random.default_rng(42)
idx_maj = np.where(y_train == 0)[0]
idx_min = np.where(y_train == 1)[0]
idx_maj_sub = rng.choice(idx_maj, size=len(idx_min), replace=False)
idx_under = np.concatenate([idx_maj_sub, idx_min])
avaliar("3. Undersampling (Treino)", RandomForestClassifier(n_estimators=60, random_state=42), X_train[idx_under], y_train[idx_under])

# 2.4 Oversampling sintético via SMOTE (apenas no treino)
X_smote, y_smote = smote_didatico(X_train, y_train, k_neighbors=5, seed=42)
avaliar("4. SMOTE Didático (Treino)", RandomForestClassifier(n_estimators=60, random_state=42), X_smote, y_smote)

df_res = pd.DataFrame(resultados)
print(df_res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\n💡 Observe como Undersampling e SMOTE elevam significativamente o Recall da classe rara!")
