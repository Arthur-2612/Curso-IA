"""
Aula 01: Fundamentos de Machine Learning
Exemplo Prático e Didático em Python

Este script demonstra o conceito mais importante da Aula 01:
A diferença fundamental entre a Programação Tradicional e o Machine Learning!

• Programação Tradicional: O humano programa as REGRAS e fornece os DADOS -> O computador gera as RESPOSTAS.
• Machine Learning: O humano fornece os DADOS e as RESPOSTAS -> O algoritmo INDUZ as REGRAS (o modelo).
"""

import numpy as np
from sklearn.linear_model import LinearRegression

def cabecalho(titulo: str):
    print("\n" + "=" * 75)
    print(f" {titulo.upper()} ")
    print("=" * 75)

# ==============================================================================
# ABORDAGEM 1: PROGRAMAÇÃO TRADICIONAL
# ==============================================================================
cabecalho("1. Abordagem Tradicional: O Humano Escreve a Regra")

def converter_celsius_para_fahrenheit_tradicional(celsius: float) -> float:
    # A regra matemática exata precisa ser conhecida e codificada à mão pelo programador:
    # F = C * 1.8 + 32
    return celsius * 1.8 + 32.0

temp_c = 25.0
temp_f_tradicional = converter_celsius_para_fahrenheit_tradicional(temp_c)
print(f"Temperatura de entrada: {temp_c}°C")
print(f"Regra codificada à mão: F = C * 1.8 + 32")
print(f"Resultado calculado: {temp_f_tradicional:.1f}°F")

# ==============================================================================
# ABORDAGEM 2: MACHINE LEARNING (APRENDIZADO POR INDUÇÃO)
# ==============================================================================
cabecalho("2. Abordagem Machine Learning: O Algoritmo Aprende a Regra")

# Fornecemos apenas exemplos históricos (Dados de Entrada X e Respostas Conhecidas y)
# Sem dizer qual é a fórmula de conversão!
X_treino_celsius = np.array([[-40], [-10], [0], [8], [15], [22], [38]], dtype=float)
y_treino_fahrenheit = np.array([-40, 14, 32, 46.4, 59, 71.6, 100.4], dtype=float)

print("Exemplos históricos fornecidos ao algoritmo (Sem dizer a fórmula):")
for c, f in zip(X_treino_celsius.flatten(), y_treino_fahrenheit):
    print(f"  • {c:5.1f}°C  corresponde a  {f:5.1f}°F")

# O modelo de Machine Learning ajusta os parâmetros matemáticos para induzir a relação
modelo = LinearRegression()
modelo.fit(X_treino_celsius, y_treino_fahrenheit)

# O que o modelo aprendeu?
coeficiente_angular = modelo.coef_[0]
intercepto = modelo.intercept_

print("\nO algoritmo aprendeu os parâmetros da equação por indução matemática:")
print(f"• Multiplicador aprendido (peso / inclinação) : {coeficiente_angular:.4f}  (Fórmula exata: 1.8)")
print(f"• Termo independente aprendido (viés / bias)   : {intercepto:.4f}  (Fórmula exata: 32.0)")

# Testando a predição para um novo valor nunca visto no treino:
temp_teste_c = np.array([[25.0]])
predicao_ml = modelo.predict(temp_teste_c)[0]

print(f"\nPredição do modelo de ML para {temp_teste_c[0][0]}°C:")
print(f"• Valor predito pelo ML : {predicao_ml:.2f}°F")
print(f"• Valor exato real      : {temp_f_tradicional:.2f}°F")

print("\n" + "=" * 75)
print(" CONCLUSÃO DA AULA 01: ")
print(" No Machine Learning, você não programa as regras: você alimenta o modelo ")
print(" com dados e exemplos, e ele descobre a função matemática por trás! ")
print("=" * 75)

if __name__ == "__main__":
    pass
