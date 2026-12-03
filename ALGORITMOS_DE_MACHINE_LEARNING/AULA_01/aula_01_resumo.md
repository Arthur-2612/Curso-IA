# Aula 01 — Regressão Linear & Correlação

> 🧩 Módulo: **Algoritmos de Machine Learning**  
> 📍 Foco: Análise de Relações Lineares, Coeficiente de Pearson, Premissas OLS, Interpretação de Coeficientes e Coeficiente de Determinação ($R^2$).

A Regressão Linear é um dos algoritmos supervisionados mais fundamentais, elegantes e amplamente utilizados na ciência de dados. Seu objetivo é modelar matematicamente a relação entre uma variável contínua de interesse (**variável dependente** ou **resposta**, $y$) e uma ou mais variáveis explicativas (**variáveis independentes** ou **preditoras**, $x$).

---

## 1. Correlação vs. Regressão

Antes de construir uma equação preditiva, é mandatório investigar se existe uma relação estatística real entre as variáveis.

| Conceito | O que mede? | Tem direção de causa/efeito? | Escala |
| :--- | :--- | :---: | :---: |
| **Correlação (Pearson $r$)** | A força e o sentido da associação linear entre duas variáveis. | ❌ Não (simétrica: $r(x,y) = r(y,x)$) | -1 a +1 |
| **Regressão Linear** | A forma funcional da relação ($y = f(x)$) para fins de predição e inferência. | ✅ Sim ($x$ explica ou prevê $y$) | Mesma unidade de $y$ |

> ⚠️ **Princípio Fundamental:** *"Correlação não implica causalidade"*. Duas variáveis podem apresentar alta correlação devido a uma terceira variável oculta (variável de confusão) ou mera coincidência estatística.

### 1.1 Coeficiente de Correlação de Pearson ($r$)

O coeficiente $r$ quantifica a intensidade da linearidade:

$$r = \frac{\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^n (x_i - \bar{x})^2} \cdot \sqrt{\sum_{i=1}^n (y_i - \bar{y})^2}}$$

- **$r = +1.0$:** Correlação linear positiva perfeita. Quando $x$ sobe, $y$ sobe proporcionalmente.
- **$r = 0.0$:** Nenhuma correlação linear (pode haver relações não-lineares, como quadráticas).
- **$r = -1.0$:** Correlação linear negativa perfeita. Quando $x$ sobe, $y$ desce proporcionalmente.

---

## 2. A Equação da Regressão Linear Simples

A reta de regressão ajustada busca aproximar os pontos experimentais minimizando as distâncias verticais:

$$\hat{y} = \beta_0 + \beta_1 x$$

Onde:
- **$\hat{y}$**: Valor estimado/predito da variável dependente.
- **$\beta_0$ (Intercepto / Coeficiente Linear)**: O valor esperado de $y$ quando $x = 0$.
- **$\beta_1$ (Inclinação / Coeficiente Angular)**: O quanto $y$ varia, em média, para cada acréscimo de 1 unidade em $x$.
- **$e_i = y_i - \hat{y}_i$ (Resíduo ou Erro)**: A diferença vertical entre o valor real observado e o valor estimado pela reta.

```
       y ▲
         │                  ● Real (y)
         │                 /│
         │                / │ Resíduo e = y - ŷ
         │        Reta   /  ▼
         │       ───────●─────── Predição (ŷ)
         │             /
         │            /
         │     β0 ───●
         └────────────────────────► x
```

### 2.1 Método dos Mínimos Quadrados Ordinários (OLS / MQO)

O método OLS encontra os valores ótimos de $\beta_0$ e $\beta_1$ minimizando a Soma dos Quadrados dos Resíduos ($SSE$):

$$\min \sum_{i=1}^n (y_i - \hat{y}_i)^2 = \min \sum_{i=1}^n (y_i - (\beta_0 + \beta_1 x_i))^2$$

As fórmulas analíticas resultantes são:

$$\beta_1 = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2} = r \cdot \frac{s_y}{s_x}$$

$$\beta_0 = \bar{y} - \beta_1 \bar{x}$$

---

## 3. Avaliação da Qualidade do Ajuste

### 3.1 Decomposição da Variância: SST, SSR e SSE

A variabilidade total observada na variável resposta $y$ pode ser decomposta em duas partes ortogonais:

$$SS_{tot} = SS_{reg} + SS_{res}$$

$$\sum_{i=1}^n (y_i - \bar{y})^2 = \sum_{i=1}^n (\hat{y}_i - \bar{y})^2 + \sum_{i=1}^n (y_i - \hat{y}_i)^2$$

- **$SS_{tot}$ (Soma Total dos Quadrados):** A dispersão total dos dados em relação à média $\bar{y}$.
- **$SS_{reg}$ (Soma dos Quadrados da Regressão):** A porção da variação que a reta de regressão conseguiu capturar e explicar.
- **$SS_{res}$ (Soma dos Quadrados dos Resíduos / SSE):** O erro remanescente não explicado pelo modelo linear.

### 3.2 Coeficiente de Determinação ($R^2$)

O $R^2$ expressa a razão entre a variância explicada e a variância total:

$$R^2 = \frac{SS_{reg}}{SS_{tot}} = 1 - \frac{SS_{res}}{SS_{tot}}$$

- Varia de **0 a 1** (ou 0% a 100%).
- Em uma regressão linear simples com um único preditor, $R^2 = r^2$.
- **$R^2$ Ajustado:** Em regressões múltiplas (vários $x$), adicionar qualquer variável aleatória nunca reduz o $R^2$. O $R^2$ ajustado penaliza a inclusão de preditores que não agregam poder explicativo real:
  $$R_{adj}^2 = 1 - \left[ \frac{(1 - R^2)(n - 1)}{n - k - 1} \right]$$
  *(onde $n$ é o número de amostras e $k$ é o número de preditores).*

### 3.3 Testes de Hipótese para os Coeficientes (Estatística $t$ e $p$-valor)

Para cada coeficiente $\beta_j$, formulamos o teste de hipótese:
- **Hipótese Nula ($H_0$):** $\beta_j = 0$ (a variável não tem qualquer efeito sobre $y$).
- **Hipótese Alternativa ($H_1$):** $\beta_j \neq 0$ (a variável possui efeito estatisticamente significativo).

A estatística de teste é:
$$t = \frac{\hat{\beta}_j - 0}{SE(\hat{\beta}_j)}$$

Se o **$p$-valor for $< 0.05$** (nível de significância de 5%), rejeitamos $H_0$ e concluímos que o preditor é estatisticamente relevante.

---

## 4. Condições e Premissas da Regressão Linear (Diagnóstico de Resíduos)

Para que os coeficientes e os testes de hipótese ($p$-valor do teste $t$ e teste $F$) sejam estatisticamente válidos, 5 premissas fundamentais devem ser satisfeitas:

1. **Linearidade:** A relação entre $x$ e $y$ deve ser intrinsecamente linear. Se o gráfico de dispersão apresentar formato de parábola ou curva sigmoide, modelos polinomiais ou não-lineares devem ser adotados.
2. **Homocedasticidade:** A variância dos erros deve ser constante ao longo de todos os níveis de predição. Se os erros formarem um cone (abrindo ou fechando), há *heterocedasticidade* (violando a premissa).
3. **Normalidade dos Resíduos:** Os erros $e_i$ devem seguir uma distribuição normal com média zero ($e \sim \mathcal{N}(0, \sigma^2)$). Verificado visualmente pelo gráfico Q-Q Plot ou testes estatísticos (Shapiro-Wilk, Jarque-Bera).
4. **Independência dos Resíduos:** Os erros não devem apresentar autocorrelação (comum em séries temporais). Avaliado pelo teste de Durbin-Watson (valor ideal próximo de 2).
5. **Ausência de Multicolinearidade Perfeita (Regressão Múltipla):** As variáveis explicativas não devem ter correlação quase perfeita entre si. Mensurado pelo VIF (*Variance Inflation Factor*). VIF > 5 ou 10 indica multicolinearidade prejudicial.

---

## 5. Caso de Estudo Clássico: Dataset `mtcars`

No dataset `mtcars`, estuda-se o consumo de combustível (`mpg` - milhas por galão) em função do peso do veículo (`wt` - em 1000 libras):
- Conforme o peso do veículo aumenta, o consumo (`mpg`) cai drasticamente.
- Trata-se de uma **correlação linear negativa forte** ($r \approx -0.87$).
- A reta de regressão permite responder: *"Qual é a economia esperada de combustível se reduzirmos o peso do carro em 500 kg?"*.
