# Aula 03 — Avaliando Desempenho de Modelos (Teste de Hipótese)

> 🧩 Módulo: **Tópicos Avançados de Machine Learning**  
> 📍 Foco: Comparação Estatística de Modelos, Custo Computacional vs. Ganho Real, Teste de Hipótese para Duas Médias Populacionais (Teste Z Bicaudal), Valor-p e Nível de Significância ($\alpha$).

Ao comparar dois algoritmos de Machine Learning, observar uma diferença pontual em um único teste (ex.: 80% vs. 78%) **não prova** que um modelo é realmente superior ao outro. A diferença pode ser fruto do acaso na divisão dos dados — e escolher um modelo muito mais caro sem evidência estatística gera desperdício de infraestrutura.

---

## 1. Cenário de Decisão (`3.1.Avaliando desempenho de modelos.pdf`)

Em um projeto de classificação, dois algoritmos foram avaliados em um primeiro experimento:
- **Naive Bayes:** Desempenho de **78%**, treinado em **3 minutos**.
- **Multilayer Perceptron (MLP):** Desempenho de **80%**, treinado em **2 horas**.

**Pergunta central:** *Essa diferença de 2% é estatisticamente significante ou ocorreu por mero acaso?*  
- Se os 2% forem **reais**, vale o custo de usar o Multilayer Perceptron.
- Caso contrário, mantemos o **Naive Bayes**, que é 40 vezes mais rápido!

---

## 2. Teste de Hipótese Comparando Duas Médias Populacionais

Para responder com rigor científico, coletamos $n_1$ e $n_2$ amostras aleatórias de desempenho de cada algoritmo (usando divisões aleatórias de treino/teste a cada rodada — sem aleatoriedade, todas as execuções teriam o mesmo resultado!).

### 2.1 Formulação das Hipóteses
- **Hipótese Nula ($H_0$):** Não há diferença real entre as médias populacionais dos modelos:
  $$H_0: \mu_x - \mu_y = 0$$
- **Hipótese Alternativa ($H_1$):** Existe diferença estatisticamente significante (teste **bicaudal**):
  $$H_1: \mu_x - \mu_y \neq 0$$

### 2.2 Estatística de Teste (Z para duas amostras grandes, $n \ge 30$)

$$Z = \frac{\bar{X} - \bar{Y}}{\sqrt{\frac{s_x^2}{n_1} + \frac{s_y^2}{n_2}}}$$

Onde:
- $\bar{X}, \bar{Y}$: médias amostrais de Naive Bayes e MLP.
- $s_x, s_y$: desvios padrão amostrais.
- $n_1, n_2$: número de execuções de cada algoritmo.

---

## 3. Resolução Passo a Passo do Exemplo dos Slides

Com $n_1 = 40$ execuções de Naive Bayes ($X$) e $n_2 = 40$ execuções de MLP ($Y$):
- $\bar{X} = 79{,}2$, $s_x = 2{,}61$ ($s_x^2 \approx 6{,}81$)
- $\bar{Y} = 79{,}8$, $s_y = 2{,}31$ ($s_y^2 \approx 5{,}34$)

1. **Diferença das médias:** $79{,}2 - 79{,}8 = -0{,}6$
2. **Erro padrão:**
   $$SE = \sqrt{\frac{6{,}81}{40} + \frac{5{,}33}{40}} \approx 0{,}55 \quad (\text{nos slides arredondado para } 0{,}54)$$
3. **Estatística Z:**
   $$Z = \frac{-0{,}6}{0{,}54} = -1{,}11$$
4. **Consulta à Tabela Z:** $P(Z \le -1{,}11) = 0{,}1335$
5. **Valor-p bicaudal:**
   $$\text{p-valor} = 2 \times 0{,}1335 = 0{,}267$$
6. **Decisão com $\alpha = 0{,}05$:**
   Como $\text{p-valor} = 0{,}267 > 0{,}05$, **não há evidências estatísticas para rejeitar $H_0$**.

> ✅ **Conclusão prática:** Não existe diferença estatisticamente significante entre Naive Bayes e Multilayer Perceptron neste cenário. A decisão mais inteligente de engenharia é adotar o **Naive Bayes** (muito mais simples, barato e rápido).

---

## 4. Laboratório Prático

Execute o exemplo completo em Python desta aula (reproduzindo o cálculo dos slides e executando um teste de hipótese real comparando `GaussianNB` vs. `MLPClassifier` em 40 partições aleatórias):

```bash
python TOPICOS_AVANCADOS_DE_MACHINE_LEARNING/AULA_03/aula_03_exemplo.py
```

> 📌 **Lembrete:** O nível de significância (\$\alpha = 0{,}05\$) controla a probabilidade máxima tolerada de cometer um Erro Tipo I (rejeitar \\$ quando ela é verdadeira).
