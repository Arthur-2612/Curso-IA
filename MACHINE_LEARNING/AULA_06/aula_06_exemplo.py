"""
Aula 06: Regras de Associação (Market Basket Analysis)
Exemplo Prático e Didático em Python

Este script demonstra na prática os conceitos fundamentais da Aula 06:
1. Definição de transações de compra (Cesta de Compras)
2. Cálculo de Suporte de itens individuais e conjuntos de itens
3. Cálculo de Confiança de regras de associação (A -> B)
4. Cálculo de Lift (Elevação) e interpretação de regras positivas, neutras e negativas
5. Reprodução programática exata do exemplo de vestuário visto nos slides (Camisa, Calça, Boné)
"""

def cabecalho(titulo: str):
    print("\n" + "=" * 75)
    print(f" {titulo.upper()} ")
    print("=" * 75)

# ==============================================================================
# PARTE 1: EXEMPLO DIDÁTICO DE SUPERMERCADO
# ==============================================================================
cabecalho("1. Análise de Cesta de Compras (Supermercado)")

# Base com 8 compras de clientes
transacoes_mercado = [
    {"pao", "leite", "manteiga"},
    {"pao", "manteiga"},
    {"cerveja", "fralda", "amendoim"},
    {"pao", "leite", "manteiga", "cafe"},
    {"cerveja", "fralda"},
    {"pao", "leite", "cafe"},
    {"cerveja", "amendoim"},
    {"pao", "manteiga", "cafe"}
]

total_transacoes = len(transacoes_mercado)
print(f"Total de compras registradas: {total_transacoes}")

def calcular_suporte(itens, base_transacoes):
    """Calcula a proporção de transações que contêm todos os itens informados."""
    itens_set = set(itens) if isinstance(itens, (list, tuple, set)) else {itens}
    ocorrencias = sum(1 for t in base_transacoes if itens_set.issubset(t))
    return ocorrencias / len(base_transacoes)

def avaliar_regra(antecedente, consequente, base_transacoes):
    """Calcula Suporte, Confiança e Lift da regra: antecedente -> consequente."""
    sup_ant = calcular_suporte(antecedente, base_transacoes)
    sup_cons = calcular_suporte(consequente, base_transacoes)
    
    conjunto = {antecedente, consequente}
    sup_conjunto = calcular_suporte(conjunto, base_transacoes)
    
    # Confiança = P(A e B) / P(A)
    confianca = sup_conjunto / sup_ant if sup_ant > 0 else 0
    
    # Lift = Confiança / P(B)
    lift = confianca / sup_cons if sup_cons > 0 else 0
    
    return {
        "regra": f"{{{antecedente}}} -> {{{consequente}}}",
        "suporte": sup_conjunto,
        "confianca": confianca,
        "lift": lift
    }

regras_teste = [
    ("pao", "manteiga"),
    ("cerveja", "fralda"),
    ("cafe", "leite"),
    ("cerveja", "pao")
]

print(f"\n{'REGRA':<25} | {'SUPORTE':<10} | {'CONFIANÇA':<10} | {'LIFT':<8} | {'INTERPRETAÇÃO'}")
print("-" * 80)

for ant, cons in regras_teste:
    res = avaliar_regra(ant, cons, transacoes_mercado)
    if res["lift"] > 1.0:
        interpretacao = "Associação Positiva! 🚀"
    elif res["lift"] == 1.0:
        interpretacao = "Independente (neutro) 🛑"
    else:
        interpretacao = "Associação Negativa 🔄"
        
    print(f"{res['regra']:<25} | {res['suporte']*100:>8.1f}% | {res['confianca']*100:>8.1f}% | {res['lift']:>8.2f} | {interpretacao}")

# ==============================================================================
# PARTE 2: REPRODUÇÃO EXATA DO ESTUDO DE CASO DOS SLIDES (VESTUÁRIO)
# ==============================================================================
cabecalho("2. Estudo de Caso dos Slides (Loja de Roupas)")

# 6 transações: todas têm calça; 3 têm camisa; 4 têm boné
transacoes_slides = [
    {"calca", "camisa", "bone"},
    {"calca", "camisa", "bone"},
    {"calca", "camisa"},
    {"calca", "bone"},
    {"calca", "bone"},
    {"calca"}
]

print(f"Total de transações da loja: {len(transacoes_slides)}")
print(f"• Suporte(Calça)  = {calcular_suporte('calca', transacoes_slides)*100:.1f}% (Presente em 100% das cestas)")
print(f"• Suporte(Camisa) = {calcular_suporte('camisa', transacoes_slides)*100:.1f}% (Presente em 50% das cestas)")
print(f"• Suporte(Boné)   = {calcular_suporte('bone', transacoes_slides)*100:.1f}% (Presente em 66.7% das cestas)")

print("\nAvaliação das Regras dos Slides:")
regras_slides = [
    ("camisa", "calca"),
    ("calca", "camisa"),
    ("bone", "calca")
]

for ant, cons in regras_slides:
    r = avaliar_regra(ant, cons, transacoes_slides)
    print(f"\nRegra: {r['regra']}")
    print(f"  • Suporte conjunto : {r['suporte']*100:.1f}%")
    print(f"  • Confiança        : {r['confianca']*100:.1f}%")
    print(f"  • Lift             : {r['lift']:.2f}")

print("\n💡 Conclusão sobre o Lift = 1.0 nos slides:")
print("Embora a confiança de {camisa}->{calça} seja 100%, o Lift é 1.0 porque TODO MUNDO")
print("já compra calça de qualquer jeito! O Lift impede que você invista dinheiro em")
print("uma promoção achando que camisa impulsionou calça quando na verdade são independentes.")
print("=" * 75)

if __name__ == "__main__":
    pass
