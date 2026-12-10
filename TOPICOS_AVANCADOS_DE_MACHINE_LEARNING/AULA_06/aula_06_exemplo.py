"""
Aula 06: Classificação Multilabel e Métricas para Multilabel
Exemplo Prático e Didático em Python (Com a Base Real Musica.csv!)

Neste script, você aprenderá:
1. Reprodução exata do cálculo de Exact Match e Hamming Loss dos slides (Slide 6.2).
2. Implementação das 3 técnicas de Transformação de Problema na base Musica.csv (Slide 6.1):
   - Binary Relevance (MultiOutputClassifier)
   - Classifier Chains (ClassifierChain)
   - Label Powerset (mapeamento de combinações únicas para multiclasse)
3. Comparação de Exact Match, Hamming Loss e F1-Micro entre as 3 abordagens.
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, hamming_loss
from sklearn.model_selection import train_test_split
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier


def divisor(titulo: str) -> None:
    print("\n" + "=" * 72)
    print(f" {titulo.upper()} ")
    print("=" * 72)


# ==============================================================================
# 1. REPRODUÇÃO EXATA DOS SLIDES: EXACT MATCH E HAMMING LOSS (Slide 6.2)
# ==============================================================================
divisor("1. Reprodução dos Slides: Exact Match e Hamming Loss")

y_true_slide = np.array([
    [1, 0, 1, 1],
    [0, 1, 0, 1],
    [1, 1, 1, 0],
    [0, 1, 1, 1],
    [1, 0, 0, 1],
])

y_pred_slide = np.array([
    [1, 0, 1, 0],  # 1 erro
    [0, 1, 0, 1],  # Exato!
    [1, 1, 0, 1],  # 2 erros
    [0, 1, 1, 1],  # Exato!
    [1, 1, 0, 1],  # 1 erro
])

exact_match_slide = accuracy_score(y_true_slide, y_pred_slide)
hamming_slide = hamming_loss(y_true_slide, y_pred_slide)
erros_totais = int(np.sum(y_true_slide != y_pred_slide))

print(f"• Total de rótulos avaliados: {y_true_slide.size} (5 amostras x 4 rótulos)")
print(f"• Distância de Hamming total: {erros_totais} posições divergentes")
print(f"• Exact Match (Subset Acc):   {exact_match_slide:.2%} (2/5 linhas idênticas)")
print(f"• Hamming Loss (Hl = 4/20):   {hamming_slide:.4f} (quanto menor, melhor!)")

# ==============================================================================
# 2. CLASSIFICAÇÃO MULTILABEL NA BASE REAL Musica.csv (Slide 6.1)
# ==============================================================================
divisor("2. Comparando Abordagens Multilabel na Base Real Musica.csv")

caminho_musica = os.path.join(os.path.dirname(__file__), "Musica.csv")
df = pd.read_csv(caminho_musica)

colunas_labels = list(df.columns[:6])
X = df.iloc[:, 6:].values
Y = df.iloc[:, :6].values

print(f"Dataset carregado: {df.shape[0]} músicas | {X.shape[1]} atributos acústicos | {Y.shape[1]} rótulos")
print(f"Rótulos emocionais: {colunas_labels}")

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.30, random_state=42)

# 2.1 Binary Relevance (1 classificador binário independente por rótulo)
br = MultiOutputClassifier(RandomForestClassifier(n_estimators=80, random_state=42))
br.fit(X_train, Y_train)
pred_br = br.predict(X_test)

# 2.2 Classifier Chains (rótulos previstos em cadeia sequencial)
cc = ClassifierChain(RandomForestClassifier(n_estimators=80, random_state=42), random_state=42)
cc.fit(X_train, Y_train)
pred_cc = cc.predict(X_test).astype(int)

# 2.3 Label Powerset (cada combinação única de rótulos vira uma classe multiclasse)
comb_para_id = {}
id_para_comb = {}
y_train_lp = []
for row in Y_train:
    chave = tuple(row.tolist())
    if chave not in comb_para_id:
        novo_id = len(comb_para_id)
        comb_para_id[chave] = novo_id
        id_para_comb[novo_id] = list(chave)
    y_train_lp.append(comb_para_id[chave])

lp = RandomForestClassifier(n_estimators=80, random_state=42).fit(X_train, y_train_lp)
pred_lp_ids = lp.predict(X_test)
pred_lp = np.array([id_para_comb[i] for i in pred_lp_ids])

print(f"\n{'Estratégia':<22} | {'Exact Match':>12} | {'Hamming Loss':>13} | {'F1-Micro':>10}")
print("-" * 66)
for nome, preds in [
    ("Binary Relevance", pred_br),
    ("Classifier Chains", pred_cc),
    ("Label Powerset", pred_lp),
]:
    em = accuracy_score(Y_test, preds)
    hl = hamming_loss(Y_test, preds)
    f1m = f1_score(Y_test, preds, average="micro")
    print(f"{nome:<22} | {em:11.2%} | {hl:13.4f} | {f1m:10.4f}")
