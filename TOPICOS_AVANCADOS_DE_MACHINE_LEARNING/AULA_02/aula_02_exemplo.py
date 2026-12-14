"""
Aula 02: Avaliando a Variabilidade de um Modelo (Intervalos de Confiança)
Exemplo Prático e Didático em Python

Neste script, você aprenderá:
1. Reprodução exata do cenário de ROI e detecção de fraudes dos slides.
2. Cálculo do Intervalo de Confiança para a Média (múltiplas execuções).
3. Cálculo do Intervalo de Confiança para a Proporção (execução única).
4. Aplicação prática em um classificador real do Scikit-Learn com 100 partições aleatórias.
"""

import math
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def divisor(titulo: str) -> None:
    print("\n" + "=" * 72)
    print(f" {titulo.upper()} ")
    print("=" * 72)


def ic_media(media: float, desvio: float, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Calcula margem de erro e limites [inf, sup] do IC para a Média."""
    margem = z * (desvio / math.sqrt(n))
    return margem, media - margem, media + margem


def ic_proporcao(p_hat: float, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Calcula margem de erro e limites [inf, sup] do IC para a Proporção."""
    margem = z * math.sqrt((p_hat * (1.0 - p_hat)) / n)
    return margem, p_hat - margem, p_hat + margem


# ==============================================================================
# 1. REPRODUÇÃO EXATA DOS SLIDES (CENÁRIO DE FRAUDE + IC)
# ==============================================================================
divisor("1. Reprodução dos Exemplos dos Slides (Confiança de 95%, Z = 1.96)")

# Exemplo 1: IC para a Média (100 modelos, média = 88.2%, desvio = 12.61%)
margem_m, inf_m, sup_m = ic_media(media=88.2, desvio=12.61, n=100, z=1.96)
print("• Intervalo de Confiança para a Média (n = 100 modelos):")
print(f"  Média = 88.20% | Desvio = 12.61% | Margem = ±{margem_m:.2f}%")
print(f"  Intervalo (95%): [{inf_m:.2f}%, {sup_m:.2f}%]")

# Exemplo 2: IC para a Proporção (n = 1000 registros, p = 0.90)
margem_p, inf_p, sup_p = ic_proporcao(p_hat=0.90, n=1000, z=1.96)
print("\n• Intervalo de Confiança para a Proporção (n = 1000 registros):")
print(f"  Proporção p = 90.00% | Margem = ±{margem_p * 100:.2f}%")
print(f"  Intervalo (95%): [{inf_p * 100:.2f}%, {sup_p * 100:.2f}%]")

# ==============================================================================
# 2. EXPERIMENTO REAL: 100 PARTIÇÕES ALEATÓRIAS NO SCIKIT-LEARN
# ==============================================================================
divisor("2. Simulação Real: Variabilidade de um Classificador de Fraude")

X, y = make_classification(
    n_samples=1500,
    n_features=12,
    n_informative=6,
    weights=[0.85, 0.15],  # 15% de fraudes como nos slides
    random_state=42,
)

# 2.1 Execução única -> IC para a Proporção
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=42)
clf_unico = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_tr, y_tr)
acc_unica = accuracy_score(y_te, clf_unico.predict(X_te))
m_p, lo_p, hi_p = ic_proporcao(acc_unica, len(y_te))

print(f"Execução única (n_teste = {len(y_te)}):")
print(f"  • Acurácia pontual: {acc_unica:.2%}")
print(f"  • IC 95% Proporção: [{lo_p:.2%}, {hi_p:.2%}] (±{m_p:.2%})")

# 2.2 30 execuções com partições aleatórias independentes -> IC para a Média
acuracias = []
for seed in range(30):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=seed)
    clf = RandomForestClassifier(n_estimators=30, random_state=seed).fit(X_tr, y_tr)
    acuracias.append(accuracy_score(y_te, clf.predict(X_te)))

media_real = float(np.mean(acuracias))
desvio_real = float(np.std(acuracias, ddof=1))
m_m, lo_m, hi_m = ic_media(media_real, desvio_real, len(acuracias))

print(f"\n30 Execuções Aleatórias Independentes:")
print(f"  • Acurácia média:   {media_real:.2%} (desvio padrão = {desvio_real:.2%})")
print(f"  • IC 95% Média:     [{lo_m:.2%}, {hi_m:.2%}] (±{m_m:.2%})")
print("\n💡 Conclusão: Reportar sempre o intervalo de confiança dá segurança real ao ROI do projeto!")

# Fim da demonstração de Intervalos de Confiança (nível de confiança padrão: 95%).
