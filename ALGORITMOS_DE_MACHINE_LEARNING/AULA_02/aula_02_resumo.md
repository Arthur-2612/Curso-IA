# Aula 02 — Teorema de Bayes e o Algoritmo Naive Bayes

> 🧩 Módulo: **Algoritmos de Machine Learning**  
> 📍 Foco: Probabilidade Condicional, Teorema de Bayes, Classificador Naive Bayes, Suavização de Laplace e Tipos de Modelos (Gaussian, Multinomial, Bernoulli).

O **Naive Bayes** é um dos algoritmos de classificação supervisionada mais célebres, rápidos e elegantes da Inteligência Artificial. Ele fundamenta suas decisões em conceitos clássicos de teoria da probabilidade, especificamente no **Teorema de Thomas Bayes** (século XVIII).

---

## 1. O Teorema de Bayes

O Teorema de Bayes permite calcular a probabilidade de um evento acontecer com base em conhecimentos anteriores ou novas evidências observadas.

Matematicamente, a probabilidade condicional de uma hipótese $C$ (classe), dado que observamos as evidências $\mathbf{X} = (x_1, x_2, \dots, x_n)$, é dada por:

$$P(C \mid \mathbf{X}) = \frac{P(\mathbf{X} \mid C) \cdot P(C)}{P(\mathbf{X})}$$

### Os 4 Componentes do Teorema:

1. **$P(C \mid \mathbf{X})$ — Probabilidade a Posteriori (*Posterior*):**  
   Qual é a probabilidade do e-mail ser **Spam**, dado que contém as palavras *"grátis"*, *"promoção"* e *"clique aqui"*?
2. **$P(\mathbf{X} \mid C)$ — Verossimilhança (*Likelihood*):**  
   Se um e-mail é comprovadamente Spam, qual é a probabilidade dele conter essas palavras?
3. **$P(C)$ — Probabilidade a Priori (*Prior*):**  
   No universo total de e-mails, qual é a proporção histórica de spams (independente do texto)?
4. **$P(\mathbf{X})$ — Evidência / Normalizador (*Evidence*):**  
   Qual é a probabilidade global de qualquer e-mail conter essas palavras? Como essa constante é igual para todas as classes, ela pode ser omitida na hora de decidir qual classe tem a maior pontuação.

---

## 2. Por que o algoritmo é chamado de "Naive" (Ingênuo)?

No mundo real, as variáveis quase sempre possuem dependências entre si. Por exemplo, em análise textual, as palavras *"cartão"* e *"crédito"* frequentemente aparecem juntas.

Calcular a probabilidade conjunta $P(x_1, x_2, \dots, x_n \mid C)$ considerando todas as possíveis combinações e interações exigiria uma quantidade colossal de dados.

O classificador faz uma suposição radicalmente simplificadora chamada de **Independência Condicional Ingênua**:  
> *Assume-se que, dada a classe $C$, todas as características $x_i$ são estritamente independentes entre si.*

Com essa premissa, a verossimilhança conjunta se torna simplesmente o **produto** das probabilidades individuais:

$$P(\mathbf{X} \mid C) = P(x_1 \mid C) \cdot P(x_2 \mid C) \cdot \dots \cdot P(x_n \mid C) = \prod_{i=1}^n P(x_i \mid C)$$

A regra de decisão final do classificador Naive Bayes seleciona a classe que maximiza esse produto:

$$\hat{y} = \arg\max_{c} \left[ P(c) \cdot \prod_{i=1}^n P(x_i \mid c) \right]$$

> 💡 **Apesar de ingênua, funciona muito bem na prática!**  
> Mesmo quando a premissa de independência é violada pelos dados, o Naive Bayes frequentemente acerta a classe vencedora (o ranking das probabilidades permanece correto, mesmo que o valor absoluto da probabilidade seja distorcido).

---

## 3. O Problema da Probabilidade Zero e a Suavização de Laplace

Imagine que durante o teste chegue uma mensagem contendo a palavra *"Bitcoins"*, mas essa palavra nunca apareceu em nenhum e-mail classificado como Spam durante o treinamento.

$$P(\text{"Bitcoins"} \mid \text{Spam}) = 0$$

Como a fórmula calcula um **produtório**, a presença desse único termo zera toda a equação:

$$P(\text{Spam}) \cdot P(\text{"ganhe"} \mid \text{Spam}) \cdot 0 \cdot P(\text{"dinheiro"} \mid \text{Spam}) = 0$$

Para resolver isso, aplica-se a **Suavização de Laplace (Laplace Smoothing)**, adicionando uma constante $\alpha$ (geralmente $\alpha = 1$) ao numerador e ajustando o denominador pelo número de categorias possíveis $K$:

$$\hat{P}(x_i \mid C) = \frac{\text{contagem}(x_i, C) + \alpha}{\text{total}(C) + \alpha \cdot K}$$

Dessa forma, nenhum termo jamais terá probabilidade zero.

---

## 4. Família de Algoritmos Naive Bayes no Scikit-Learn

Dependendo do tipo e distribuição dos dados de entrada, seleciona-se uma variante matemática específica:

| Variante | Tipo de Dados / Features | Distribuição Assumida | Caso de Uso Típico |
| :--- | :--- | :--- | :--- |
| **`GaussianNB`** | Numéricos contínuos (float) | Normal Gaussiana: $P(x_i \mid C) = \frac{1}{\sqrt{2\pi\sigma_c^2}} \exp\left(-\frac{(x_i - \mu_c)^2}{2\sigma_c^2}\right)$ | Diagnósticos médicos, biometria, sensores físicos. |
| **`MultinomialNB`** | Contagens discretas (inteiros) | Multinomial | Processamento de Texto (NLP), contagem de palavras (Bag of Words / TF-IDF). |
| **`ComplementNB`** | Contagens desbalanceadas | Multinomial adaptada para classes raras | Classificação de texto com forte desbalanceamento entre classes. |
| **`BernoulliNB`** | Booleanos binários (0 ou 1) | Bernoulli multivariada | Detecção de presença/ausência de termos, bag-of-words binário. |
| **`CategoricalNB`** | Categóricos nominais (discretos) | Categórica pura | Dados tabulares categóricos (ex: cor dos olhos, tipo de sangue). |

---

## 5. Prós e Contras do Naive Bayes

### Vantagens:
- **Velocidade computacional extrema:** Treinamento e inferência são quase instantâneos ($O(n)$ linear).
- **Poucos dados:** Funciona bem mesmo com conjuntos de treino pequenos.
- **Robustez a ruído e atributos irrelevantes:** Atributos irrelevantes recebem probabilidades uniformes e não afetam muito a decisão.
- **Excelente para alta dimensionalidade:** É o padrão de ouro para classificação de texto e detecção de spam.

### Desvantagens:
- A suposição de independência pode degradar o desempenho se fortes correlações forem essenciais para distinguir as classes.
- As probabilidades estimadas ($\hat{P}$) tendem a ser muito confiantes (calibração ruim), servindo melhor para ordenação/classificação do que para inferência de risco probabilístico exato.
