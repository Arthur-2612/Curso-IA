"""
Aula 08: Algoritmo Apriori e Regras de Associação
Exemplo Prático e Didático em Python (Com a Base Real de Transações do Curso!)

Neste script, você aprenderá:
1. Como carregar e processar um banco de dados de transações (Transacoes.txt).
2. Como funciona a lógica do Algoritmo Apriori (geração de itemsets frequentes).
3. Como calcular as 3 métricas fundamentais: Suporte, Confiança e Lift.
4. Como filtrar e ranquear as regras de associação mais valiosas para o negócio.
"""

import os
from itertools import combinations
import pandas as pd

def divisor(titulo: str):
    print("\n" + "=" * 70)
    print(f" {titulo.upper()} ")
    print("=" * 70)

# ==============================================================================
# 1. LEITURA E PROCESSAMENTO DA BASE DE TRANSAÇÕES
# ==============================================================================
divisor("1. Leitura das Transações Comerciais")

caminho_transacoes = os.path.join(os.path.dirname(__file__), "Transacoes.txt")

transacoes = []
with open(caminho_transacoes, "r", encoding="utf-8") as f:
    for linha in f:
        linha_limpa = linha.strip()
        if linha_limpa:
            itens = [item.strip() for item in linha_limpa.split(",") if item.strip()]
            transacoes.append(frozenset(itens))

total_transacoes = len(transacoes)
print(f"Total de transações carregadas: {total_transacoes}")
print("\nExemplo das 5 primeiras transações:")
for i, t in enumerate(transacoes[:5], start=1):
    print(f"  Carrinho {i:02d}: {list(t)}")

# ==============================================================================
# 2. CÁLCULO DO SUPORTE DE ITENS INDIVIDUAIS (L1)
# ==============================================================================
divisor("2. Frequência e Suporte Individual dos Produtos")

todos_itens = set().union(*transacoes)
suporte_individuais = {}

for item in sorted(todos_itens):
    contagem = sum(1 for t in transacoes if item in t)
    suporte = contagem / total_transacoes
    suporte_individuais[item] = suporte
    print(f"• Produto: {item:<18} | Aparições: {contagem:2d}/{total_transacoes} | Suporte: {suporte:6.2%}")

# ==============================================================================
# 3. IMPLEMENTAÇÃO DO APRIORI: BUSCA DE ITEMSETS FREQUENTES
# ==============================================================================
divisor("3. Mineração de Regras de Associação (Apriori)")

SUPORTE_MINIMO = 0.30     # O conjunto deve aparecer em pelo menos 30% das compras
CONFIANCA_MINIMA = 0.60   # A regra deve ter precisão de pelo menos 60%

regras_encontradas = []

# Analisamos pares e trios de itens
for tamanho in [2, 3]:
    for combo in combinations(todos_itens, tamanho):
        combo_set = frozenset(combo)
        # Suporte do conjunto completo
        freq_combo = sum(1 for t in transacoes if combo_set.issubset(t))
        suporte_combo = freq_combo / total_transacoes
        
        if suporte_combo < SUPORTE_MINIMO:
            continue  # Poda Apriori: descarta conjuntos infrequentes
            
        # Gera todas as combinações Antecedente -> Consequente
        for tamanho_antecedente in range(1, tamanho):
            for ant in combinations(combo, tamanho_antecedente):
                antecedente = frozenset(ant)
                consequente = frozenset(combo_set - antecedente)
                
                # Suporte do antecedente
                freq_ant = sum(1 for t in transacoes if antecedente.issubset(t))
                suporte_ant = freq_ant / total_transacoes
                
                # Suporte do consequente
                freq_cons = sum(1 for t in transacoes if consequente.issubset(t))
                suporte_cons = freq_cons / total_transacoes
                
                # Confiança = P(Antecedente e Consequente) / P(Antecedente)
                confianca = suporte_combo / suporte_ant
                
                # Lift = Confiança / Suporte(Consequente)
                lift = confianca / suporte_cons
                
                if confianca >= CONFIANCA_MINIMA:
                    regras_encontradas.append({
                        "Antecedente": ", ".join(sorted(antecedente)),
                        "Consequente": ", ".join(sorted(consequente)),
                        "Suporte": round(suporte_combo, 4),
                        "Confiança": round(confianca, 4),
                        "Lift": round(lift, 4)
                    })

df_regras = pd.DataFrame(regras_encontradas)
# Ordenamos pelo Lift para encontrar as associações mais fortes
df_regras = df_regras.sort_values(by="Lift", ascending=False).drop_duplicates().reset_index(drop=True)

print(f"Total de regras fortes descobertas: {len(df_regras)}")
print(df_regras.to_string(index=False))

# ==============================================================================
# 4. INSIGHTS E RECOMENDAÇÕES PARA A TOMADA DE DECISÃO
# ==============================================================================
divisor("4. Insights Comerciais para o Gerente de Vendas")

melhor_regra = df_regras.iloc[0]
print(f"🌟 Regra com Maior Lift: 'SE {melhor_regra['Antecedente']} -> ENTÃO {melhor_regra['Consequente']}'")
print(f"   • Suporte:   {melhor_regra['Suporte']:.2%} das compras contém essa combinação.")
print(f"   • Confiança: {melhor_regra['Confiança']:.2%} dos compradores de '{melhor_regra['Antecedente']}' levam '{melhor_regra['Consequente']}'.")
print(f"   • Lift:      {melhor_regra['Lift']:.2f}x mais provável do que por mero acaso!")
print("\nRecomendações Práticas:")
print("1. Criar um Kit promocional unindo os dois itens no catálogo online.")
print("2. Posicionar os produtos lado a lado na loja física para cross-selling.")
print("3. Configurar cupom automático de desconto no Consequente quando o cliente adicionar o Antecedente.")
