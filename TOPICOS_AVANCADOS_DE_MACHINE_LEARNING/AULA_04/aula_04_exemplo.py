"""
Aula 04: Custo e Classificação Sensível ao Custo
Exemplo Prático e Didático em Python

Neste script, você aprenderá:
1. Reprodução exata da Matriz de Custo dos slides (Modelo A 70% vs. Modelo B 69%).
2. Como calcular o prejuízo financeiro a partir da Matriz de Confusão.
3. Como otimizar o limiar de decisão (threshold) de um classificador probabilístico
   para minimizar o custo total de negócio.
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


def divisor(titulo: str) -> None:
    print("\n" + "=" * 72)
    print(f" {titulo.upper()} ")
    print("=" * 72)


# ==============================================================================
# 1. REPRODUÇÃO EXATA DOS SLIDES (EMPRÉSTIMO / PREVENÇÃO DE FRAUDE)
# ==============================================================================
divisor("1. Reprodução dos Slides: Acurácia vs. Prejuízo Financeiro")

CUSTO_FP = 1000.0  # Ceder empréstimo a mau pagador (Perda de Dinheiro)
CUSTO_FN = 450.0   # Negar empréstimo a bom pagador (Perda de Oportunidade)

modelos_slides = {
    "Modelo A (70% acerto)": {"fp": 250, "fn": 50},
    "Modelo B (69% acerto)": {"fp": 230, "fn": 80},
}

for nome, erros in modelos_slides.items():
    perda_fp = erros["fp"] * CUSTO_FP
    perda_fn = erros["fn"] * CUSTO_FN
    total = perda_fp + perda_fn
    print(f"• {nome}:")
    print(f"    Perda de Dinheiro     (FP={erros['fp']:3d} x R$ 1.000) = R$ {perda_fp:>10,.2f}")
    print(f"    Perda de Oportunidade (FN={erros['fn']:3d} x R$   450) = R$ {perda_fn:>10,.2f}")
    print(f"    --> PERDA TOTAL                                  = R$ {total:>10,.2f}\n")

print("💡 Conclusão dos slides: O Modelo B economiza R$ 6.500,00 mesmo com menor acurácia!")

# ==============================================================================
# 2. OTIMIZAÇÃO DE LIMIAR (THRESHOLD) ORIENTADA A CUSTO NO SCIKIT-LEARN
# ==============================================================================
divisor("2. Otimizando o Limiar de Decisão para Minimizar Custo Real")

# Classe 1 = Bom pagador (aprovar empréstimo) | Classe 0 = Mau pagador (negar)
# FP = prever 1 (aprovar) quando real é 0 (mau pagador) -> custo R$ 1.000
# FN = prever 0 (negar) quando real é 1 (bom pagador)   -> custo R$ 450
X, y = make_classification(
    n_samples=2000, n_features=12, n_informative=6,
    weights=[0.35, 0.65], random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)

modelo = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
probs_aprovar = modelo.predict_proba(X_test)[:, 1]

melhor_threshold = 0.50
menor_custo = float("inf")

print(f"{'Limiar':>8} | {'Acurácia':>9} | {'FP':>4} | {'FN':>4} | {'Custo Total (R$)':>16}")
print("-" * 55)

for limiar in np.arange(0.30, 0.85, 0.05):
    y_pred = (probs_aprovar >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    custo = fp * CUSTO_FP + fn * CUSTO_FN
    acc = accuracy_score(y_test, y_pred)
    print(f"{limiar:8.2f} | {acc:8.2%} | {fp:4d} | {fn:4d} | R$ {custo:13,.2f}")
    if custo < menor_custo:
        menor_custo = custo
        melhor_threshold = float(limiar)

# Comparação com o limiar padrão 0.50
y_padrao = (probs_aprovar >= 0.50).astype(int)
_, fp_p, fn_p, _ = confusion_matrix(y_test, y_padrao).ravel()
custo_padrao = fp_p * CUSTO_FP + fn_p * CUSTO_FN

print("\n🌟 Resultado da Otimização:")
print(f"• Limiar padrão (0.50):      Custo = R$ {custo_padrao:,.2f}")
print(f"• Melhor limiar ({melhor_threshold:.2f}):      Custo = R$ {menor_custo:,.2f}")
print(f"• Economia gerada no teste:  R$ {custo_padrao - menor_custo:,.2f}")

# Fim da demonstração de Matriz de Custo e otimização de limiar de decisão.
