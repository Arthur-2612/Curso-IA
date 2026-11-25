"""
Aula 02: Estrutura de Dados em Machine Learning
Exemplo Prático e Didático em Python

Este script demonstra na prática os conceitos fundamentais da Aula 02:
1. Instâncias (linhas / registros de entidades reais)
2. Atributos previsores (colunas / características / features)
3. Classe / Alvo (rótulo meta / target / label)
4. Separação formal em Matriz de Características (X) e Vetor Alvo (y)
5. Tipos de dados em ML: Numéricos (Contínuos e Discretos) e Categóricos (Nominais e Ordinais)
"""

import pandas as pd
import numpy as np

def cabecalho(titulo: str):
    print("\n" + "=" * 75)
    print(f" {titulo.upper()} ")
    print("=" * 75)

# ==============================================================================
# 1. CRIANDO A TABELA DE DADOS BRUTA (DATAFRAME)
# ==============================================================================
cabecalho("1. Anatomia dos Dados: Instâncias, Atributos e Classe")

dados = {
    # Atributo Categórico Nominal (sem ordem intrínseca)
    'cidade': ['São Paulo', 'Rio de Janeiro', 'Curitiba', 'São Paulo', 'Belo Horizonte'],
    
    # Atributo Categórico Ordinal (com hierarquia natural)
    'nivel_fidelidade': ['Bronze', 'Prata', 'Ouro', 'Bronze', 'Platina'],
    
    # Atributo Numérico Discreto (contagem inteira)
    'compras_ano': [3, 12, 25, 2, 40],
    
    # Atributo Numérico Contínuo (escala real contínua)
    'ticket_medio': [149.90, 320.50, 780.00, 89.90, 1250.00],
    
    # CLASSE / TARGET / RÓTULO (O que queremos prever no futuro: 1=VIP, 0=Padrão)
    'cliente_vip': [0, 1, 1, 0, 1]
}

df = pd.DataFrame(dados)

print("Tabela Completa (DataFrame):")
print(df)
print(f"\n• Dimensão da tabela: {df.shape[0]} instâncias (linhas) x {df.shape[1]} colunas.")

# ==============================================================================
# 2. ANÁLISE DOS TIPOS DE ATRIBUTOS
# ==============================================================================
cabecalho("2. Tipagem de Variáveis para Machine Learning")

tipos_atributos = {
    'cidade': 'Categórico Nominal (requer One-Hot Encoding antes do modelo)',
    'nivel_fidelidade': 'Categórico Ordinal (requer Ordinal Encoding mapeando ordem)',
    'compras_ano': 'Numérico Discreto (valores inteiros contáveis)',
    'ticket_medio': 'Numérico Contínuo (valores monetários contínuos)',
    'cliente_vip': 'Classe Alvo Binária (Variável dependente y)'
}

for col, tipo in tipos_atributos.items():
    print(f"• Coluna '{col:<18}': {tipo}")

# ==============================================================================
# 3. SEPARAÇÃO EM MATRIZ X E VETOR Y
# ==============================================================================
cabecalho("3. A Separação Sagrada: Matriz X e Vetor y")

# Matriz X: Contém apenas os atributos previsores (Features)
X = df.drop(columns=['cliente_vip'])

# Vetor y: Contém estritamente a variável resposta (Target)
y = df['cliente_vip']

print(f"Matriz X (Features) - Shape: {X.shape} (Bidimensional)")
print(X)

print(f"\nVetor y (Target)   - Shape: {y.shape} (Unidimensional)")
print(y.values)

print("\n" + "=" * 75)
print(" CONCLUSÃO DA AULA 02: ")
print(" Todo problema de ML começa com a organização estruturada dos dados: ")
print(" Instâncias formam as linhas, atributos formam as colunas de X, ")
print(" e a classe meta forma o vetor y a ser previsto! ")
print("=" * 75)

if __name__ == "__main__":
    pass
