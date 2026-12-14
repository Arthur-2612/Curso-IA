"""
Aula 03: Avaliando Desempenho de Modelos (Teste de Hipótese)
Exemplo Prático e Didático em Python

Neste script, você aprenderá:
1. Reprodução exata do Teste Z bicaudal dos slides (Naive Bayes vs. MLP).
2. Como gerar 40 amostras aleatórias de desempenho para dois modelos reais no Scikit-Learn.
3. Como interpretar o valor-p frente ao nível de significância alfa (0.05) considerando o custo computacional.
"""

import math
import time
import numpy as np
from scipy.stats import norm
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def divisor(titulo: str) -> None:
    print("\n" + "=" * 72)
    print(f" {titulo.upper()} ")
    print("=" * 72)


def teste_z_duas_medias(
    media_x: float, sx: float, n1: int,
    media_y: float, sy: float, n2: int,
    alfa: float = 0.05
) -> dict:
    """Executa o Teste Z bicaudal para comparação de duas médias populacionais."""
    diff = media_x - media_y
    erro_padrao = math.sqrt((sx ** 2) / n1 + (sy ** 2) / n2)
    z_stat = diff / erro_padrao
    p_unilateral = float(norm.cdf(-abs(z_stat)))
    p_valor = 2.0 * p_unilateral
    rejeita_h0 = p_valor < alfa
    return {
        "diff": diff,
        "erro_padrao": erro_padrao,
        "z": z_stat,
        "p_valor": p_valor,
        "rejeita_h0": rejeita_h0,
    }


# ==============================================================================
# 1. REPRODUÇÃO EXATA DO EXEMPLO DOS SLIDES (NAIVE BAYES vs. MLP)
# ==============================================================================
divisor("1. Reprodução dos Slides: Naive Bayes vs. Multilayer Perceptron")

res_slide = teste_z_duas_medias(
    media_x=79.2, sx=2.61, n1=40,
    media_y=79.8, sy=2.31, n2=40,
    alfa=0.05
)
print(f"• Diferença das médias (X - Y): {res_slide['diff']:.2f}")
print(f"• Erro padrão (SE):             {res_slide['erro_padrao']:.4f}")
print(f"• Estatística Z:                {res_slide['z']:.4f}")
print(f"• Valor-p (bicaudal):           {res_slide['p_valor']:.4f} (alfa = 0.05)")
decisao = "REJEITA H0 (diferença real)" if res_slide["rejeita_h0"] else "NÃO REJEITA H0 (sem evidência de diferença)"
print(f"• Decisão Estatística:          {decisao}")

# ==============================================================================
# 2. EXPERIMENTO REAL EM PYTHON: 40 EXECUÇÕES ALEATÓRIAS (NB vs. MLP)
# ==============================================================================
divisor("2. Experimento Real (40 Partições Aleatórias): GaussianNB vs. MLP")

dados = load_breast_cancer()
X, y = dados.data, dados.target

scores_nb, scores_mlp = [], []
tempo_nb, tempo_mlp = 0.0, 0.0

for seed in range(40):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=seed)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    t0 = time.perf_counter()
    nb = GaussianNB().fit(X_tr_s, y_tr)
    tempo_nb += time.perf_counter() - t0
    scores_nb.append(accuracy_score(y_te, nb.predict(X_te_s)) * 100)

    t0 = time.perf_counter()
    mlp = MLPClassifier(hidden_layer_sizes=(20,), max_iter=600, random_state=seed).fit(X_tr_s, y_tr)
    tempo_mlp += time.perf_counter() - t0
    scores_mlp.append(accuracy_score(y_te, mlp.predict(X_te_s)) * 100)

res_real = teste_z_duas_medias(
    float(np.mean(scores_nb)), float(np.std(scores_nb, ddof=1)), len(scores_nb),
    float(np.mean(scores_mlp)), float(np.std(scores_mlp, ddof=1)), len(scores_mlp),
    alfa=0.05
)

print(f"• Naive Bayes: Média = {np.mean(scores_nb):.2f}% (±{np.std(scores_nb, ddof=1):.2f}%) | Tempo total = {tempo_nb:.3f}s")
print(f"• MLP:         Média = {np.mean(scores_mlp):.2f}% (±{np.std(scores_mlp, ddof=1):.2f}%) | Tempo total = {tempo_mlp:.3f}s")
print(f"• Estatística Z = {res_real['z']:.4f} | p-valor = {res_real['p_valor']:.6f}")
if res_real["rejeita_h0"]:
    print("• Conclusão: Há diferença estatisticamente significante (p < 0.05) — avalie se o ganho justifica o tempo extra!")
else:
    print("• Conclusão: Não há diferença estatisticamente significante — prefira o modelo mais simples e rápido!")

# Fim da demonstração do Teste Z bicaudal para comparação entre classificadores.
