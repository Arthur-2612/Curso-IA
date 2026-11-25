"""
Aula 04: Classificação, Regressão, Codificação e Dimensionamento
Exemplo Prático e Didático em Python

Este script demonstra na prática os conceitos fundamentais da Aula 04:
1. Codificação de variáveis categóricas (One-Hot Encoding)
2. Dimensionamento de características numéricas (StandardScaler)
3. Treinamento e avaliação de um modelo de Classificação (Matriz de Confusão, Acurácia, Precisão, Recall, F1)
4. Treinamento e avaliação de um modelo de Regressão (MAE, MSE, RMSE, R²)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

def cabecalho(titulo: str):
    print("\n" + "=" * 70)
    print(f" {titulo.upper()} ")
    print("=" * 70)

# ==============================================================================
# PARTE 1: CLASSIFICAÇÃO (PREVISÃO DE APROVAÇÃO DE EMPRÉSTIMO)
# ==============================================================================
cabecalho("1. Classificação: Preparação e Treinamento")

# Criamos um DataFrame didático simulando clientes de um banco
dados_clientes = pd.DataFrame({
    'idade': [22, 45, 33, 54, 21, 62, 38, 41, 29, 50, 23, 49, 31, 58, 25, 47, 36, 52, 28, 44],
    'renda_mensal': [2500, 8000, 4200, 11000, 1800, 12500, 5200, 7100, 3100, 9500,
                     2100, 8900, 3900, 10200, 2700, 7800, 4900, 9100, 3300, 6800],
    'escolaridade': ['Medio', 'Superior', 'Pos', 'Pos', 'Medio', 'Pos', 'Superior', 'Superior', 'Medio', 'Pos',
                     'Medio', 'Pos', 'Superior', 'Pos', 'Medio', 'Superior', 'Superior', 'Pos', 'Medio', 'Superior'],
    'historico_inadimplente': ['Sim', 'Nao', 'Nao', 'Nao', 'Sim', 'Nao', 'Nao', 'Nao', 'Sim', 'Nao',
                               'Sim', 'Nao', 'Nao', 'Nao', 'Sim', 'Nao', 'Nao', 'Nao', 'Sim', 'Nao'],
    # Alvo (y): 1 = Aprovado, 0 = Negado
    'aprovado': [0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1]
})

print("Exemplo dos primeiros registros da base:")
print(dados_clientes.head())

# 1.1 Codificação de Variáveis Categóricas (One-Hot Encoding com drop_first=True)
print("\nAplicando One-Hot Encoding nas colunas 'escolaridade' e 'historico_inadimplente'...")
df_encoded = pd.get_dummies(dados_clientes, columns=['escolaridade', 'historico_inadimplente'], drop_first=True)

# 1.2 Separação em X (features) e y (alvo)
X_class = df_encoded.drop(columns=['aprovado'])
y_class = df_encoded['aprovado']

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_class, y_class, test_size=0.3, random_state=42, stratify=y_class
)

# 1.3 Dimensionamento de Características (Padronização com StandardScaler)
print("Padronizando as variáveis numéricas (média=0, desvio-padrão=1)...")
scaler = StandardScaler()
X_train_c_scaled = scaler.fit_transform(X_train_c)
X_test_c_scaled = scaler.transform(X_test_c)

# 1.4 Treinamento do Modelo de Classificação (Regressão Logística)
modelo_class = LogisticRegression(random_state=42)
modelo_class.fit(X_train_c_scaled, y_train_c)
y_pred_c = modelo_class.predict(X_test_c_scaled)

# ==============================================================================
# PARTE 2: AVALIAÇÃO DE PERFORMANCE DA CLASSIFICAÇÃO
# ==============================================================================
cabecalho("2. Avaliação de Performance (Matriz de Confusão e Métricas)")

cm = confusion_matrix(y_test_c, y_pred_c)
acuracia = accuracy_score(y_test_c, y_pred_c)
precisao = precision_score(y_test_c, y_pred_c, zero_division=0)
recall = recall_score(y_test_c, y_pred_c, zero_division=0)
f1 = f1_score(y_test_c, y_pred_c, zero_division=0)

print(f"Matriz de Confusão:")
print(f"                Predito Negado (0) | Predito Aprovado (1)")
print(f"Real Negado (0)        {cm[0, 0]:<12} | {cm[0, 1]:<12}")
print(f"Real Aprovado (1)      {cm[1, 0]:<12} | {cm[1, 1]:<12}")

print("\nRelatório de Métricas:")
print(f"• Acurácia : {acuracia * 100:.2f}%  (Acertos gerais no total)")
print(f"• Precisão : {precisao * 100:.2f}%  (Dos preditos como Aprovado, quantos eram realmente)")
print(f"• Recall   : {recall * 100:.2f}%  (Dos que eram Aprovados reais, quantos o modelo achou)")
print(f"• F1-Score : {f1 * 100:.2f}%  (Média harmônica entre Precisão e Recall)")

# ==============================================================================
# PARTE 3: REGRESSÃO E SUAS MÉTRICAS (MAE, MSE, RMSE, R²)
# ==============================================================================
cabecalho("3. Regressão: Previsão de Renda Contínua e Métricas")

# Vamos prever 'renda_mensal' com base na idade
X_reg = dados_clientes[['idade']]
y_reg = dados_clientes['renda_mensal']

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_reg, y_reg, test_size=0.3, random_state=42
)

modelo_reg = LinearRegression()
modelo_reg.fit(X_train_r, y_train_r)
y_pred_r = modelo_reg.predict(X_test_r)

mae = mean_absolute_error(y_test_r, y_pred_r)
mse = mean_squared_error(y_test_r, y_pred_r)
rmse = np.sqrt(mse)
r2 = r2_score(y_test_r, y_pred_r)

print("Comparativo de Valores Reais vs. Preditos na Regressão:")
for real, pred in zip(y_test_r, y_pred_r):
    print(f"  Real: R$ {real:8.2f} | Predito: R$ {pred:8.2f} | Diferença: R$ {abs(real-pred):7.2f}")

print("\nMétricas de Performance para Regressão:")
print(f"• MAE (Erro Médio Absoluto) : R$ {mae:.2f}")
print(f"• MSE (Erro Médio Quadrático): {mse:.2f}")
print(f"• RMSE (Raiz do Erro Quad.)  : R$ {rmse:.2f} (mesma unidade da renda)")
print(f"• R² (Coef. de Determinação) : {r2:.4f} ({r2 * 100:.1f}% da variação explicada)")

print("\n" + "=" * 70)
print(" Execução concluída com sucesso! ")
print("=" * 70)

if __name__ == "__main__":
    pass
