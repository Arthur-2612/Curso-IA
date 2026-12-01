# Aula 08 — Algoritmo Apriori e Regras de Associação

> 🧩 Módulo: **Algoritmos de Machine Learning**  
> 📍 Foco: Mineração de Dados, Análise de Cesta de Compras (*Market Basket Analysis*), Algoritmo Apriori, Princípio da Antimonotonia, Métricas de Suporte, Confiança e Lift.

As **Regras de Associação** constituem uma área fundamental da Mineração de Dados (*Data Mining*) voltada para a descoberta de relações, afinidades e padrões ocultos de coocorrência entre itens em grandes bases de transações comerciais. O exemplo mais emblemático do mundo dos negócios é a clássica **Análise de Cesta de Compras**.

---

## 1. O que é uma Regra de Associação?

Uma regra de associação tem o formato lógico condicional:

$$\text{Se } X \implies \text{então } Y \quad (\text{ou } \{ \text{Antecedente} \} \implies \{ \text{Consequente} \})$$

- **Antecedente ($X$):** O conjunto de itens inicial observado no carrinho de compras.
- **Consequente ($Y$):** O conjunto de itens que tende a ser adquirido em conjunto quando $X$ está presente.
- **Regra:** $X$ e $Y$ são conjuntos disjuntos ($X \cap Y = \emptyset$).
- **Exemplo Clássico:** $\{\text{Pão, Manteiga}\} \implies \{\text{Café}\}$.

---

## 2. As Três Métricas Fundamentais de Avaliação

Para separar regras comerciais genuínas e lucrativas de meras coincidências estatísticas, avaliamos três métricas matemáticas:

### 2.1 Suporte (*Support*)
Mede a popularidade global ou frequência relativa com que um determinado conjunto de itens aparece no total de transações ($N$):

$$\text{Suporte}(X \implies Y) = \frac{\text{Número de transações contendo } X \cup Y}{N} = P(X \cap Y)$$

- **Interpretação:** Se de 1.000 clientes, 200 compraram Cerveja e Petiscos juntos, o Suporte é de $200 / 1000 = 0.20$ (20%).
- Serve como um **filtro de relevância**: regras com suporte insignificante (ex: 0.001%) geralmente não justificam ações logísticas ou campanhas caras de marketing.

### 2.2 Confiança (*Confidence*)
Mede a probabilidade condicional de o cliente comprar o item $Y$, dado que ele já colocou o item $X$ no carrinho:

$$\text{Confiança}(X \implies Y) = \frac{\text{Suporte}(X \cup Y)}{\text{Suporte}(X)} = \frac{P(X \cap Y)}{P(X)} = P(Y \mid X)$$

- **Interpretação:** Dos clientes que compraram Cerveja, quantos % também levaram Petiscos?
- Se a confiança for de 80%, significa que 8 a cada 10 compradores de Cerveja também compraram Petiscos.

### 2.3 Lift (Alavancagem / Razão de Dependência)
Mede a força da associação controlando pela popularidade independente do consequente $Y$:

$$\text{Lift}(X \implies Y) = \frac{\text{Confiança}(X \implies Y)}{\text{Suporte}(Y)} = \frac{P(X \cap Y)}{P(X) \cdot P(Y)}$$

O **Lift** é a métrica mais decisiva para validar a regra:
- **$\text{Lift} = 1.0$:** Os eventos são **estatisticamente independentes**. A compra de $X$ não exerce nenhuma influência sobre a compra de $Y$ (a coocorrência decorre de mero acaso).
- **$\text{Lift} > 1.0$:** Há uma **associação positiva forte**. A compra de $X$ impulsiona diretamente a compra de $Y$! Quanto maior o Lift, mais potente é a regra.
- **$\text{Lift} < 1.0$:** Há uma **associação negativa (substituição)**. Clientes que compram $X$ têm menor propensão a comprar $Y$ (ex: duas marcas concorrentes de refrigerante).

---

## 3. O Desafio Computacional e o Princípio Apriori

Se um supermercado tem 10.000 produtos diferentes em estoque, o número de combinações possíveis de produtos é $2^{10.000} - 1$, uma escala astronômica incalculável por força bruta.

O algoritmo **Apriori** (proposto por Agrawal e Srikant em 1994) resolve essa explosão combinatória através do **Princípio da Antimonotonia**:

> 🛡️ **Propriedade Apriori:**  
> *Todos os subconjuntos de um conjunto de itens frequente também devem ser frequentes.*  
> **Contrapositiva (Regra de Poda):**  
> *Se um conjunto de itens é infrequente (suporte < limiar mínimo), todos os seus superconjuntos também serão necessariamente infrequentes e podem ser podados imediatamente da busca!*

```
                     {A, B, C} (Se {A, B} for infrequente,
                      /     \     {A, B, C} nem precisa ser testado!)
                  {A, B}   {B, C}
                   /   \   /   \
                 {A}    {B}    {C}
```

Essa poda agressiva reduz em mais de 99% o espaço de busca, tornando o cálculo das regras extremamente rápido.

> 💡 **Apriori vs. FP-Growth:**  
> Embora o algoritmo Apriori seja o padrão clássico e intuitivo, para bases com milhões de transações o algoritmo **FP-Growth** (*Frequent Pattern Growth*) costuma ser utilizado como alternativa, pois comprime os dados em uma árvore (*FP-tree*) e evita varreduras repetidas em disco.

---

## 4. Aplicações Práticas no Mercado
1. **Layout e Posicionamento de Prateleiras:** Alocar produtos com alto Lift em corredores estratégicos ou próximos entre si para estimular compras combinadas.
2. **Sistemas de Recomendação de E-commerce:** Exibir *"Clientes que compraram este item também levaram..."*.
3. **Cross-Selling e Promoções Combo:** Criar kits de produtos ou cupons de desconto inteligentes (oferecer desconto no consequente quando o cliente adicionar o antecedente).
