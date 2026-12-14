# Aula 02 — Avaliando a Variabilidade de um Modelo (Intervalos de Confiança)

> 🧩 Módulo: **Tópicos Avançados de Machine Learning**  
> 📍 Foco: Variabilidade Amostral, Risco de Negócio e ROI, Intervalo de Confiança para a Média, Intervalo de Confiança para a Proporção.

Um erro clássico ao apresentar um projeto de Machine Learning para executivos é afirmar uma taxa de acerto pontual fixa (ex.: *"nosso modelo acerta exatamente 90%"*). Como modelos são treinados e avaliados em **amostras**, o desempenho real em produção sempre está sujeito à **variabilidade estatística** — além do agravante de que o comportamento do negócio pode mudar (*concept drift*) mais rápido do que a atualização do modelo.

---

## 1. Cenário de Negócio (`2.1.Avaliando a variabilidade de um modelo.pdf`)

Considere um e-commerce com o seguinte cenário:
- **Produto a preço fixo:** R\$ 50,00
- **Volume mensal:** 30.000 transações
- **Taxa atual de fraude:** 15% (4.500 fraudes/mês) → **Perda de R\$ 225.000,00/mês**
- **Faturamento mensal líquido de fraudes:** R\$ 1.275.000,00 (Margem de lucro de 5% = R\$ 63.750,00)

Um cientista de dados propõe um modelo com **90% de acerto** para reduzir a fraude de 15% para 10% (reduzindo perdas em R\$ 75.000/mês), com custo de projeto de R\$ 300.000,00 e **ROI estimado em 4 meses**.

**Pergunta central:** *É seguro garantir 90% de acerto ao cliente?*  
**Resposta:** **Não!** Devemos quantificar a incerteza estatística usando **Intervalos de Confiança (IC)**.

---

## 2. Intervalo de Confiança para a Média

Utilizado quando treinamos o modelo **várias vezes** ($n$ execuções com partições aleatórias independentes de treino e teste) e calculamos a média $\bar{X}$ e o desvio padrão $\sigma$ (ou $s$) das taxas de acerto:

$$IC_{\text{média}} = \bar{X} \pm z \cdot \left(\frac{\sigma}{\sqrt{n}}\right)$$

### Exemplo dos Slides:
- Número de modelos treinados: $n = 100$
- Nível de confiança: $95\% \implies z = 1{,}96$
- Média de acerto: $\bar{X} = 88{,}2\%$
- Desvio padrão: $\sigma = 12{,}61\%$

$$IC = 88{,}2 \pm 1{,}96 \cdot \left(\frac{12{,}61}{\sqrt{100}}\right) = 88{,}2 \pm 2{,}47 \implies [85{,}73\%,\; 90{,}67\%]$$

> ⚠️ **Premissa obrigatória:** Os dados de treino de cada execução devem ser selecionados por funções aleatórias que garantam **a mesma probabilidade de seleção** para todos os registros.

---

## 3. Intervalo de Confiança para a Proporção

Utilizado quando o modelo é treinado e avaliado **uma única vez** em uma amostra de $n$ registros, observando uma proporção de acertos $\hat{p} = P(\text{acerto})$ e de erros $1 - \hat{p} = P(\text{erro})$:

$$IC_{\text{proporção}} = \hat{p} \pm z \cdot \sqrt{\frac{\hat{p}(1 - \hat{p})}{n}}$$

### Exemplo dos Slides:
- Tamanho da amostra: $n = 1.000$ registros
- Nível de confiança: $95\% \implies z = 1{,}96$
- Proporção de acertos: $\hat{p} = 0{,}90$ (erro $= 0{,}10$)

$$IC = 0{,}90 \pm 1{,}96 \cdot \sqrt{\frac{0{,}90 \cdot 0{,}10}{1000}} = 0{,}90 \pm 0{,}0186 \approx 0{,}90 \pm 0{,}02 \implies [88\%,\; 92\%]$$

---

## 4. Comparativo Prático

| Abordagem | Quando usar? | Vantagem Principal |
| :--- | :--- | :--- |
| **IC para a Média** | Múltiplos treinos (ex.: validação cruzada repetida / bootstrap) | Captura a variabilidade da escolha de treino/teste e do próprio algoritmo. |
| **IC para a Proporção** | Modelo treinado uma única vez (ex.: alto custo computacional) | Cálculo imediato com apenas uma avaliação no conjunto de teste. |

---

## 5. Laboratório Prático

Execute o exemplo completo em Python desta aula (reproduzindo os cálculos dos slides e executando simulações reais com `scikit-learn`):

```bash
python TOPICOS_AVANCADOS_DE_MACHINE_LEARNING/AULA_02/aula_02_exemplo.py
```

> 📌 **Valores críticos de Z mais comuns:** 90% → `1,645` | 95% → `1,96` | 99% → `2,576`.
