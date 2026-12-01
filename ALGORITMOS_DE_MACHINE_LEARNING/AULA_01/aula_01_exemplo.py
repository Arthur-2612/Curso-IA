"""
Aula 01: Regressão Linear & Correlação de Pearson
Exemplo Prático e Didático em Python

Neste script, você aprenderá:
1. Como calcular a Correlação de Pearson para avaliar a força da relação linear.
2. Como ajustar uma Regressão Linear Simples via Scikit-Learn.
3. Como interpretar os coeficientes (Intercepto e Inclinação).
4. Como avaliar a qualidade do modelo através do Coeficiente de Determinação (R²).
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

def divisor(titulo: str) -> None:
    """Imprime um separador visual formatado no terminal."""
    print("\n" + "=" * 70)
    print(f" {titulo.upper()} ")
    print("=" * 70)

# ==============================================================================
# 1. CRIAÇÃO DO CONJUNTO DE DADOS DIDÁTICO (Caso: Horas de Estudo vs Nota)
# ==============================================================================
divisor("1. Visualização dos Dados Brutos")

# X = Horas de Estudo semanais
# y = Nota obtida no exame final (0 a 100)
dados = {
    "Horas_Estudo": [1.5, 2.0, 3.2, 4.0, 5.5, 6.0, 7.2, 8.5, 9.0, 10.0],
    "Nota_Exame":   [45.0, 50.0, 58.0, 62.0, 75.0, 78.0, 84.0, 91.0, 93.0, 98.0]
}

df = pd.DataFrame(dados)
print("Amostra dos Dados Coletados:")
print(df.to_string(index=False))

# ==============================================================================
# 2. CÁLCULO DA CORRELAÇÃO DE PEARSON (r)
# ==============================================================================
divisor("2. Análise de Correlação de Pearson")

# O coeficiente r mede a direção e a força da relação linear (-1 a +1)
r_pearson = df["Horas_Estudo"].corr(df["Nota_Exame"])

print(f"Coeficiente de Pearson (r): {r_pearson:.4f}")
if r_pearson > 0.8:
    print("-> Interpretação: Correlação Linear Positiva FORTÍSSIMA!")
    print("-> Significado: Quanto mais horas de estudo, maior tende a ser a nota.")

# ==============================================================================
# 3. AJUSTE DO MODELO DE REGRESSÃO LINEAR (OLS)
# ==============================================================================
divisor("3. Treinamento da Regressão Linear Simples")

# O Scikit-Learn espera X como matriz bidimensional (n_amostras, n_features)
X = df[["Horas_Estudo"]]
y = df["Nota_Exame"]

modelo = LinearRegression()
modelo.fit(X, y)

beta_0 = modelo.intercept_      # Intercepto (ponto onde a reta corta o eixo Y)
beta_1 = modelo.coef_[0]        # Inclinação / Coeficiente Angular

print("Equação da Reta de Regressão Ajustada:")
print(f"  Nota_Estimada = {beta_0:.2f} + ({beta_1:.2f} * Horas_Estudo)")
print("\nInterpretação dos Coeficientes:")
print(f"  • Intercepto (Beta 0 = {beta_0:.2f}): Nota estimada para quem estuda 0 horas.")
print(f"  • Inclinação (Beta 1 = {beta_1:.2f}): A cada 1 hora a mais de estudo, a nota aumenta em média {beta_1:.2f} pontos.")

# ==============================================================================
# 4. AVALIAÇÃO DA QUALIDADE DO AJUSTE (MÉTRICAS)
# ==============================================================================
divisor("4. Métricas de Avaliação do Modelo")

y_pred = modelo.predict(X)
r2 = r2_score(y, y_pred)
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)

print(f"Coeficiente de Determinação (R²): {r2:.4f} ({r2 * 100:.2f}%)")
print(f"Erro Médio Quadrático (MSE):      {mse:.2f}")
print(f"Raiz do Erro Médio (RMSE):        {rmse:.2f} pontos")
print("\n-> Interpretação do R²:")
print(f"   {r2 * 100:.2f}% da variação nas notas dos alunos é explicada diretamente")
print("   pela quantidade de horas de estudo dedicadas!")

# ==============================================================================
# 5. PREDIÇÃO COM DADOS NOVOS (INFERÊNCIA)
# ==============================================================================
divisor("5. Predição para Novos Alunos")

novos_estudantes = pd.DataFrame({"Horas_Estudo": [3.5, 6.5, 11.0]})
previsoes = modelo.predict(novos_estudantes)

for h, n in zip(novos_estudantes["Horas_Estudo"], previsoes):
    print(f"• Aluno que estuda {h:4.1f}h/semana -> Nota prevista: {n:5.1f} pontos")
