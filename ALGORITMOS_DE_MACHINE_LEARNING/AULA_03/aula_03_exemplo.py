"""
Aula 03: Redes Bayesianas (Bayesian Networks)
Exemplo Prático e Didático em Python

Neste script, você aprenderá:
1. Como modelar um Grafo Acíclico Direcionado (DAG) e suas Tabelas de Probabilidade Condicional (CPTs).
2. Como calcular a Distribuição de Probabilidade Conjunta P(X1, ..., Xn).
3. Como realizar Inferência Exata (Diagnóstica e Preditiva) sob incerteza.
4. Como o efeito 'Explaining Away' funciona na prática.

Cenário Modelado (Grafo Clássico de Pearl):
      [ Nublado (C) ]
         /       \
        ▼         ▼
  [ Regador (S) ] [ Chuva (R) ]
        \         /
         ▼       ▼
    [ Grama Molhada (W) ]
"""

import numpy as np
import pandas as pd

def divisor(titulo: str):
    print("\n" + "=" * 70)
    print(f" {titulo.upper()} ")
    print("=" * 70)

# ==============================================================================
# 1. DEFINIÇÃO DA ESTRUTURA E DAS TABELAS DE PROBABILIDADE CONDICIONAL (CPTs)
# ==============================================================================
divisor("1. Definição das Probabilidades Condicionais (CPTs)")

# Nó 1: C = Nublado (Cloudy) -> Raiz
# P(C = True) = 0.50, P(C = False) = 0.50
P_C = {True: 0.50, False: 0.50}

# Nó 2: S = Regador Ligado (Sprinkler) dado C
# P(S = True | C = True)  = 0.10 (se está nublado, o regador liga menos)
# P(S = True | C = False) = 0.50
P_S_dado_C = {
    True:  {True: 0.10, False: 0.90},
    False: {True: 0.50, False: 0.50}
}

# Nó 3: R = Chuva (Rain) dado C
# P(R = True | C = True)  = 0.80 (se está nublado, chance alta de chuva)
# P(R = True | C = False) = 0.20
P_R_dado_C = {
    True:  {True: 0.80, False: 0.20},
    False: {True: 0.20, False: 0.80}
}

# Nó 4: W = Grama Molhada (Wet Grass) dado S e R (Colisor / Efeito Comum)
# Se ambos aconteceram: 99% de chance de molhar
# Se apenas regador: 90%
# Se apenas chuva: 90%
# Se nenhum dos dois: 0%
P_W_dado_S_R = {
    (True,  True):  {True: 0.99, False: 0.01},
    (True,  False): {True: 0.90, False: 0.10},
    (False, True):  {True: 0.90, False: 0.10},
    (False, False): {True: 0.00, False: 1.00}
}

print("Tabelas CPTs configuradas com sucesso!")
print(f"• P(Nublado = Sim) = {P_C[True]:.2f}")
print(f"• P(Chuva = Sim | Nublado = Sim) = {P_R_dado_C[True][True]:.2f}")
print(f"• P(Regador = Sim | Nublado = Não) = {P_S_dado_C[False][True]:.2f}")

# ==============================================================================
# 2. CÁLCULO DA DISTRIBUIÇÃO CONJUNTA COMPLETA: P(C, S, R, W)
# ==============================================================================
divisor("2. Distribuição de Probabilidade Conjunta")

# P(C, S, R, W) = P(C) * P(S|C) * P(R|C) * P(W|S,R)
linhas = []
for c in [True, False]:
    for s in [True, False]:
        for r in [True, False]:
            for w in [True, False]:
                prob = (
                    P_C[c] *
                    P_S_dado_C[c][s] *
                    P_R_dado_C[c][r] *
                    P_W_dado_S_R[(s, r)][w]
                )
                linhas.append({
                    "Nublado": c,
                    "Regador": s,
                    "Chuva": r,
                    "GramaMolhada": w,
                    "Probabilidade": prob
                })

df_conjunta = pd.DataFrame(linhas)
print(f"Total de estados possíveis calculados: {len(df_conjunta)}")
print(f"Soma de todas as probabilidades conjuntas: {df_conjunta['Probabilidade'].sum():.4f}")
print("\nPrimeiras 6 combinações conjuntas:")
print(df_conjunta.head(6).to_string(index=False))

# ==============================================================================
# 3. INFERÊNCIA PREDITIVA (Causas -> Efeito)
# ==============================================================================
divisor("3. Inferência Preditiva: Qual a chance da Grama ficar Molhada?")

# P(W = True) = Soma de todas as probabilidades conjuntas onde W == True
prob_grama_molhada = df_conjunta[df_conjunta["GramaMolhada"] == True]["Probabilidade"].sum()
print(f"Probabilidade Marginal a Priori de a Grama estar Molhada: {prob_grama_molhada:.2%}")

# ==============================================================================
# 4. INFERÊNCIA DIAGNÓSTICA (Efeito Observado -> Causa)
# ==============================================================================
divisor("4. Inferência Diagnóstica: Vemos que a Grama ESTÁ MOLHADA!")

# Evidência observada: W = True
# Queremos calcular P(R = True | W = True) = P(R = True, W = True) / P(W = True)
df_grama_molhada = df_conjunta[df_conjunta["GramaMolhada"] == True]

prob_chuva_dado_molhada = (
    df_grama_molhada[df_grama_molhada["Chuva"] == True]["Probabilidade"].sum() /
    prob_grama_molhada
)

prob_regador_dado_molhada = (
    df_grama_molhada[df_grama_molhada["Regador"] == True]["Probabilidade"].sum() /
    prob_grama_molhada
)

print(f"Sabendo que a grama está molhada:")
print(f"  • Probabilidade de ter Chovido:        {prob_chuva_dado_molhada:.2%}")
print(f"  • Probabilidade do Regador ter ligado: {prob_regador_dado_molhada:.2%}")

# ==============================================================================
# 5. EFEITO 'EXPLAINING AWAY' (Intercausal)
# ==============================================================================
divisor("5. Raciocínio Intercausal (Explaining Away)")

# Além de saber que a grama está molhada, descobrimos que o REGADOR estava LIGADO (S = True)!
# O que acontece com a probabilidade de ter chovido?
df_molhada_e_regador = df_conjunta[
    (df_conjunta["GramaMolhada"] == True) & (df_conjunta["Regador"] == True)
]

prob_chuva_dado_molhada_e_regador = (
    df_molhada_e_regador[df_molhada_e_regador["Chuva"] == True]["Probabilidade"].sum() /
    df_molhada_e_regador["Probabilidade"].sum()
)

print("Nova Evidência: Confirmamos que o REGADOR ESTAVA LIGADO!")
print(f"  • A probabilidade de Chuva caiu de {prob_chuva_dado_molhada:.2%} para {prob_chuva_dado_molhada_e_regador:.2%}!")
print("-> Explicação: Uma causa confirmada (Regador) 'explica e descarta' parte da necessidade da outra causa (Chuva).")
