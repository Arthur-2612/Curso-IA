# 📚 Resumo da Aula 06: Regras de Associação (Association Rules)

> **Objetivo:** Compreender de forma completa, didática e intuitiva a mineração de **Regras de Associação (Association Rules)** e Análise de Cesta de Compras (*Market Basket Analysis*). Você aprenderá a calcular e interpretar o tripé fundamental (**Suporte, Confiança e Lift**), entenderá o funcionamento dos algoritmos **Apriori** e **FP-Growth**, e verá um exemplo prático em Python simples e fácil de entender.

---

## 📑 Sumário

1. [O Que São Regras de Associação?](#1-o-que-são-regras-de-associação)
2. [Aplicações no Mundo Real](#2-aplicações-no-mundo-real)
3. [A Tríade Fundamental: Suporte, Confiança e Lift](#3-a-tríade-fundamental-suporte-confiança-e-lift)
4. [Estudo de Caso Resolvido Passo a Passo (Exemplo dos Slides)](#4-estudo-de-caso-resolvido-passo-a-passo-exemplo-dos-slides)
5. [Algoritmos Principais: Apriori vs. FP-Growth](#5-algoritmos-principais-apriori-vs-fp-growth)
6. [Tabela Comparativa: Apriori vs. FP-Growth](#6-tabela-comparativa-apriori-vs-fp-growth)
7. [Laboratório Prático em Python](#7-laboratório-prático-em-python)
8. [Armadilhas Comuns e Boas Práticas](#8-armadilhas-comuns-e-boas-práticas)
9. [Resumo em Tópicos e Exercício de Fixação](#9-resumo-em-tópicos-e-exercício-de-fixação)

---

## 1. O Que São Regras de Associação?

A mineração de **Regras de Associação** é uma técnica clássica de **Aprendizado Não Supervisionado** cujo objetivo é encontrar relações ocultas, padrões frequentes e dependências entre diferentes itens em grandes bases de dados transacionais.

A forma canônica de uma regra de associação é expressa como uma implicação lógica:

$$\text{Se } \{A\} \longrightarrow \text{Então } \{B\}$$

Onde:
- **$A$ (Antecedente):** O item ou conjunto de itens que foi comprado/selecionado primeiro.
- **$B$ (Consequente):** O item ou conjunto de itens que tende a ser comprado/selecionado em conjunto com o antecedente.

```
       TRANSAÇÕES DO SUPERMERCADO                         REGRA DESCOBERTA
       
       Transação 1: {Pão, Manteiga, Café}
       Transação 2: {Pão, Manteiga}          ──────►      {Pão} ──► {Manteiga}
       Transação 3: {Cerveja, Fralda}                     "Quem compra Pão tende
       Transação 4: {Pão, Manteiga, Leite}                 a comprar Manteiga!"
```

### 💡 Analogia do Mundo Real: A Análise de Cesta de Compras
> Imagine o dono de um supermercado observando o caixa durante um mês inteiro. Ele não quer apenas saber qual produto vende mais individualmente; ele quer saber **quais produtos andam de mãos dadas**. 
> Se ele descobrir que pessoas que compram café quase sempre levam biscoito junto, ele pode:
> 1. Colocar o biscoito ao lado do café para facilitar a compra.
> 2. Ou colocar o biscoito no fundo do corredor oposto, forçando o cliente a passar por dezenas de outros produtos no caminho!

---

## 2. Aplicações no Mundo Real

As regras de associação vão muito além do carrinho de supermercado:

| Domínio | Aplicação Prática |
| :--- | :--- |
| **Varejo Físico e Supermercados** | Organização da disposição física dos corredores (*layout store*), criação de combos e promoções casadas. |
| **E-commerce (Amazon, Mercado Livre)** | Vitrines de recomendação automática: *"Clientes que compraram este livro também se interessaram por..."*. |
| **Streaming (Spotify, Netflix)** | Geração de playlists automáticas baseadas em músicas que costumam ser ouvidas na mesma sessão por milhões de usuários. |
| **Segurança e Detecção de Intrusão** | Descoberta de sequências típicas de comandos ou acessos a portas de rede que indicam o início de um ciberataque. |
| **Medicina e Diagnóstico Clínico** | Associação de sintomas combinados a doenças raras, ou identificação de efeitos colaterais resultantes da ingestão simultânea de múltiplos medicamentos. |
| **Análise de Avaliações de Clientes** | Associação de palavras e tópicos em reviews negativas (ex: "atraso" frequentemente associado a "suporte ausente"). |

---

## 3. A Tríade Fundamental: Suporte, Confiança e Lift

Para avaliar a relevância e a veracidade de uma regra $A \rightarrow B$, utilizamos três métricas estatísticas essenciais:

```mermaid
flowchart TD
    Metricas["Métricas de Regras de Associação"]
    
    Metricas --> Sup["1. SUPORTE (Frequência)<br>Qual a porcentagem de transações onde os itens aparecem juntos?"]
    Metricas --> Conf["2. CONFIANÇA (Certeza condicional)<br>Dos que compraram A, quantos % também compraram B?"]
    Metricas --> Lift["3. LIFT (Força real da regra)<br>A presença de A realmente impulsiona B além do acaso?"]
```

---

### 3.1 Suporte (Support)

O **Suporte** mede a **frequência absoluta ou relativa** com que um item (ou conjunto de itens) aparece no total de transações analisadas.

- **Suporte de um item isolado $A$:**
  $$\text{Suporte}(A) = \frac{\text{Número de transações contendo } A}{\text{Total de transações}}$$

- **Suporte conjunto de $A$ e $B$:**
  $$\text{Suporte}(A, B) = \frac{\text{Número de transações contendo } A \text{ e } B \text{ juntos}}{\text{Total de transações}}$$

> **Para que serve?** Serve como filtro de relevância inicial. Se uma regra tem suporte baixíssimo (por exemplo, aconteceu em apenas 1 compra entre 100.000), ela pode ter sido mera coincidência e não tem relevância estatística ou comercial.

---

### 3.2 Confiança (Confidence)

A **Confiança** indica a probabilidade condicional de que uma transação contenha o item $B$, dado que ela já contém o item $A$:

$$\text{Confiança}(A \rightarrow B) = \frac{\text{Suporte}(A, B)}{\text{Suporte}(A)} = P(B \mid A)$$

> **Interpretação:** "Se um cliente comprou $A$, qual é a chance (de 0% a 100%) de ele também ter colocado $B$ na cesta?"

*⚠️ Atenção:* A confiança mede a direção da regra. Em geral:
$$\text{Confiança}(A \rightarrow B) \neq \text{Confiança}(B \rightarrow A)$$

---

### 3.3 Lift (Força da Regra / Elevação)

O **Lift** é a métrica mais importante para validar se uma regra é realmente útil ou se é apenas uma ilusão estatística. 

O Lift compara a confiança da regra com a probabilidade natural de $B$ ser comprado sozinho:

$$\text{Lift}(A \rightarrow B) = \frac{\text{Confiança}(A \rightarrow B)}{\text{Suporte}(B)} = \frac{\text{Suporte}(A, B)}{\text{Suporte}(A) \times \text{Suporte}(B)}$$

#### Interpretação do Valor do Lift:

| Valor do Lift | Significado | O que fazer? |
| :---: | :--- | :--- |
| **$\text{Lift} > 1$** | **Associação Positiva:** A presença de $A$ **aumenta** significativamente a chance de comprar $B$. Os itens se complementam! | 🚀 **Regra Valiosa!** Use para combos, recomendações e vitrines. |
| **$\text{Lift} = 1$** | **Independência:** A e B são eventos independentes. O cliente comprar $A$ não altera em absolutamente nada a chance de comprar $B$. | 🛑 **Descarte.** A relação é mero fruto do acaso ou da alta popularidade individual de $B$. |
| **$\text{Lift} < 1$** | **Associação Negativa:** A presença de $A$ **diminui** a chance de comprar $B$. Os itens concorrem entre si ou são substitutos. | 🔄 **Itens Concorrentes:** (ex: se comprou margarina, dificilmente comprará manteiga na mesma compra). |

---

## 4. Estudo de Caso Resolvido Passo a Passo (Exemplo dos Slides)

Vamos examinar detalhadamente o exemplo apresentado nos slides da aula.

Considere uma loja de roupas com um histórico de **6 transações** de clientes:
- **Total de Transações ($N$):** 6
- **Calça:** Presente em **todas as 6 transações** $\rightarrow \text{Suporte}(\text{Calça}) = \frac{6}{6} = 1{,}0$ (100%)
- **Camisa:** Presente em **3 transações** $\rightarrow \text{Suporte}(\text{Camisa}) = \frac{3}{6} = 0{,}5$ (50%)
- **Boné:** Presente em **4 transações** $\rightarrow \text{Suporte}(\text{Boné}) = \frac{4}{6} \approx 0{,}67$ (67%)
- **Camisa + Calça juntas:** Presentes em **3 transações** $\rightarrow \text{Suporte}(\text{Camisa, Calça}) = \frac{3}{6} = 0{,}5$
- **Boné + Calça juntos:** Presentes em **4 transações** $\rightarrow \text{Suporte}(\text{Boné, Calça}) = \frac{4}{6} \approx 0{,}67$

---

### Caso 1: "Quem compra Camisa também compra Calça?" ($\text{Camisa} \rightarrow \text{Calça}$)

1. **Suporte:**
   $$\text{Suporte}(\text{Camisa, Calça}) = \frac{3}{6} = 0{,}5 \text{ (50\%)}$$
2. **Confiança:**
   $$\text{Confiança}(\text{Camisa} \rightarrow \text{Calça}) = \frac{\text{Suporte}(\text{Camisa, Calça})}{\text{Suporte}(\text{Camisa})} = \frac{0{,}5}{0{,}5} = 1{,}0 \text{ (100\%)}$$
   *(100% dos clientes que compraram camisa também levaram calça!)*
3. **Lift:**
   $$\text{Lift}(\text{Camisa} \rightarrow \text{Calça}) = \frac{\text{Confiança}}{\text{Suporte}(\text{Calça})} = \frac{1{,}0}{1{,}0} = 1{,}0$$

---

### Caso 2: "Quem compra Calça também compra Camisa?" ($\text{Calça} \rightarrow \text{Camisa}$)

1. **Suporte:**
   $$\text{Suporte}(\text{Calça, Camisa}) = \frac{3}{6} = 0{,}5 \text{ (50\%)}$$
2. **Confiança:**
   $$\text{Confiança}(\text{Calça} \rightarrow \text{Camisa}) = \frac{\text{Suporte}(\text{Calça, Camisa})}{\text{Suporte}(\text{Calça})} = \frac{0{,}5}{1{,}0} = 0{,}5 \text{ (50\%)}$$
   *(Apenas 50% dos que compraram calça também levaram camisa! Note que a direção inverte a confiança!)*
3. **Lift:**
   $$\text{Lift}(\text{Calça} \rightarrow \text{Camisa}) = \frac{\text{Confiança}}{\text{Suporte}(\text{Camisa})} = \frac{0{,}5}{0{,}5} = 1{,}0$$

---

### Caso 3: "Quem compra Boné também compra Calça?" ($\text{Boné} \rightarrow \text{Calça}$)

1. **Suporte:**
   $$\text{Suporte}(\text{Boné, Calça}) = \frac{4}{6} \approx 0{,}67 \text{ (67\%)}$$
2. **Confiança:**
   $$\text{Confiança}(\text{Boné} \rightarrow \text{Calça}) = \frac{\text{Suporte}(\text{Boné, Calça})}{\text{Suporte}(\text{Boné})} = \frac{0{,}67}{0{,}67} = 1{,}0 \text{ (100\%)}$$
3. **Lift:**
   $$\text{Lift}(\text{Boné} \rightarrow \text{Calça}) = \frac{\text{Confiança}}{\text{Suporte}(\text{Calça})} = \frac{1{,}0}{1{,}0} = 1{,}0$$

---

### 🧐 Por que o Lift deu exatamente 1,0 em todos os casos?
> **Lição Fundamental de Engenharia de Dados:**
> Observe que a confiança foi de 100% no Caso 1 e no Caso 3. Um analista desatento diria: *"Nossa, regra perfeita!"*.
> Mas por que o Lift foi $1{,}0$?
> Porque **todo mundo compra calça nessa loja (suporte de 100%)**! 
> O fato de alguém comprar camisa ou boné não aumentou a chance de levar calça em nada: a chance já era de 100% de qualquer forma! O Lift igual a 1 comprova que esses eventos são **independentes**. É por isso que você **nunca** deve tomar decisões comerciais olhando apenas para a Confiança sem calcular o Lift!

---

## 5. Algoritmos Principais: Apriori vs. FP-Growth

Calcular todas as combinações possíveis de itens na força bruta é inviável (com apenas 100 produtos em um mercado, existem mais de $2^{100}$ combinações possíveis). Para contornar essa explosão combinatória, surgiram dois algoritmos fundamentais:

```mermaid
flowchart LR
    Dados["Base de Transações"] --> Apriori["Algoritmo APRIORI<br>(Gera candidatos em camadas sucessivas + poda)"]
    Dados --> FPGrowth["Algoritmo FP-GROWTH<br>(Estrutura compacta FP-Tree em memória)"]
```

---

### 5.1 O Algoritmo Apriori

O algoritmo **Apriori** baseia-se na propriedade do fechamento descendente (*Downward Closure Property* ou *Princípio Apriori*):

> **Princípio Apriori:**
> - Se um conjunto de itens é **frequente**, todos os seus subconjuntos também são obrigatoriamente frequentes.
> - **A Regra de Ouro da Poda (Contrapositiva):** Se um conjunto de itens for **infrequente** (suporte menor que o limite mínimo), **qualquer conjunto maior que o contenha também será infrequente** e pode ser descartado imediatamente sem precisar ser contado!

#### Exemplo de Poda Apriori:
Se o item `{Uva}` não atingiu o suporte mínimo:
- O algoritmo poda sumariamente `{Uva, Maçã}`, `{Uva, Pão}`, `{Uva, Maçã, Leite}`, etc.
- Milhões de combinações desnecessárias são eliminadas da busca.

#### Gargalo do Apriori:
O Apriori precisa ler todo o banco de dados do disco **múltiplas vezes** (uma varredura para conjuntos de 1 item, outra para pares, outra para trios, etc.). Em bases com milhões de registros, ele se torna muito lento.

---

### 5.2 O Algoritmo FP-Growth (Frequent Pattern Growth)

O **FP-Growth** foi criado para superar a lentidão do Apriori:
- **Não gera candidatos combinatórios intermediários.**
- Lê o banco de dados apenas **duas vezes**.
- Constrói na memória RAM uma estrutura em árvore compacta chamada **FP-Tree** (*Frequent Pattern Tree*), onde transações com itens em comum compartilham os mesmos nós e galhos.
- Minera os padrões frequentes diretamente da árvore de forma recursiva por divisão e conquista.
- **Resultado:** É tipicamente dezenas de vezes mais rápido que o Apriori em bases de grande escala.

---

## 6. Tabela Comparativa: Apriori vs. FP-Growth

| Característica | Apriori | FP-Growth |
| :--- | :--- | :--- |
| **Estratégia de Busca** | Geração e teste de conjuntos candidatos | Mineração direta em árvore (sem candidatos) |
| **Estrutura de Dados** | Matrizes / Listas planas | Árvore compacta em memória (**FP-Tree**) |
| **Acessos ao Disco (Scans)** | Múltiplos (proporcional ao tamanho das regras) | Apenas **2 varreduras** no total |
| **Velocidade de Execução** | Mais lento em bases grandes | Muito mais rápido e eficiente |
| **Facilidade de Entendimento** | Extremamente simples e didático | Estrutura de dados um pouco mais elaborada |

---

## 7. Laboratório Prático em Python

Abaixo temos um código em Python puro (sem necessidade de instalar bibliotecas pesadas), que demonstra o cálculo exato do **Suporte, Confiança e Lift** para uma base transacional:

```python
"""
LABORATÓRIO PRÁTICO: MINERAÇÃO DE REGRAS DE ASSOCIAÇÃO
Cálculo de Suporte, Confiança e Lift em Python Didático.
"""

# ==============================================================================
# PASSO 1: BASE DE TRANSAÇÕES DO SUPERMERCADO
# Cada lista interna representa os itens comprados por um cliente no caixa
# ==============================================================================
transacoes = [
    {"pao", "leite", "manteiga"},
    {"pao", "manteiga"},
    {"cerveja", "fralda", "amendoim"},
    {"pao", "leite", "manteiga", "cafe"},
    {"cerveja", "fralda"},
    {"pao", "leite", "cafe"},
    {"cerveja", "amendoim"},
    {"pao", "manteiga", "cafe"}
]

total_transacoes = len(transacoes)
print(f"Total de compras registradas: {total_transacoes}\n")

# ==============================================================================
# PASSO 2: FUNÇÕES AUXILIARES DE CÁLCULO
# ==============================================================================
def calcular_suporte(itens):
    """Calcula a proporção de transações que contêm todos os itens informados."""
    itens_set = set(itens) if isinstance(itens, (list, tuple)) else {itens}
    ocorrencias = sum(1 for t in transacoes if itens_set.issubset(t))
    return ocorrencias / total_transacoes

def avaliar_regra(antecedente, consequente):
    """Calcula Suporte, Confiança e Lift da regra: antecedente -> consequente."""
    sup_antecedente = calcular_suporte(antecedente)
    sup_consequente = calcular_suporte(consequente)
    
    itens_unidos = [antecedente, consequente]
    sup_conjunto = calcular_suporte(itens_unidos)
    
    # Confiança = P(A e B) / P(A)
    confianca = sup_conjunto / sup_antecedente if sup_antecedente > 0 else 0
    
    # Lift = Confiança / P(B)
    lift = confianca / sup_consequente if sup_consequente > 0 else 0
    
    return {
        "regra": f"{{{antecedente}}} -> {{{consequente}}}",
        "suporte": sup_conjunto,
        "confianca": confianca,
        "lift": lift
    }

# ==============================================================================
# PASSO 3: AVALIANDO REGRAS DE INTERESSE
# ==============================================================================
regras_teste = [
    ("pao", "manteiga"),
    ("cerveja", "fralda"),
    ("cafe", "leite"),
    ("cerveja", "pao")
]

print(f"{'REGRA':<25} | {'SUPORTE':<10} | {'CONFIANÇA':<10} | {'LIFT':<8} | {'INTERPRETAÇÃO'}")
print("-" * 75)

for ant, cons in regras_teste:
    res = avaliar_regra(ant, cons)
    
    # Interpretando o Lift
    if res["lift"] > 1.0:
        interpretacao = "Associação Positiva! 🚀"
    elif res["lift"] == 1.0:
        interpretacao = "Independente (neutro) 🛑"
    else:
        interpretacao = "Associação Negativa 🔄"
        
    print(f"{res['regra']:<25} | {res['suporte']*100:>8.1f}% | {res['confianca']*100:>8.1f}% | {res['lift']:>8.2f} | {interpretacao}")
```

### O Que os Resultados Revelam?
- Regras como `{cerveja} -> {fralda}` e `{pao} -> {manteiga}` apresentam **$\text{Lift} > 1$**, provando cientificamente que um produto alavanca a venda do outro.
- Se testarmos produtos sem nenhuma relação (ex: `{cerveja} -> {pao}`), o Lift ficará abaixo de 1 ou próximo de 1, indicando ausência de sinergia de compra.

---

## 8. Armadilhas Comuns e Boas Práticas

### ⚠️ Armadilha 1: Se Apaixonar por Alta Confiança sem Olhar o Lift
Se um produto for vendido para 95% dos clientes (ex: sacola plástica ou pão francês), a confiança de qualquer regra que aponte para ele será de quase 100%. No entanto, o Lift será $1{,}0$ (neutro). Não invista em campanhas de marketing baseadas apenas em confiança!

### ⚠️ Armadilha 2: Configurar o Suporte Mínimo Muito Baixo ou Muito Alto
- **Suporte Mínimo Alto Demais:** Você só descobrirá regras óbvias e triviais que já conhecia (ex: quem compra impressora compra tinta).
- **Suporte Mínimo Baixo Demais:** O algoritmo sofrerá explosão combinatória e encontrará milhares de associações espúrias (coincidências de um único cliente em um dia específico).

---

## 9. Resumo em Tópicos e Exercício de Fixação

### 📌 Resumo Rápido:
1. **Regras de Associação:** Descobrem relações na forma $\{A\} \rightarrow \{B\}$ em bases transacionais não supervisionadas.
2. **Suporte:** Frequência com que os itens aparecem juntos no total de compras.
3. **Confiança:** Probabilidade de comprar $B$ sabendo que $A$ foi comprado ($P(B|A)$).
4. **Lift:** Mede a força real da regra:
   - $> 1$: Relação positiva forte (alavancagem real).
   - $= 1$: Independência (não há efeito real).
   - $< 1$: Relação negativa (produtos concorrentes ou substitutos).
5. **Apriori:** Utiliza poda baseada na contrapositiva: se um conjunto é infrequente, seus supersets também são.
6. **FP-Growth:** Mais rápido que o Apriori por minerar padrões diretamente de uma árvore compacta (**FP-Tree**) sem gerar candidatos.

---

### 🧠 Exercício Prático de Fixação

**Cenário:** Em uma loja de informática com 1.000 clientes:
- 200 compraram um Teclado Mecânico.
- 100 compraram um Mouse Gamer.
- 80 compraram Teclado Mecânico e Mouse Gamer juntos.

Calcule mentalmente ou no papel a regra: **$\{\text{Teclado}\} \rightarrow \{\text{Mouse}\}$**:
1. Qual é o **Suporte** conjunto?
2. Qual é a **Confiança**?
3. Qual é o **Lift**? A associação é positiva?

<details>
<summary>👉 Clique para ver a resposta comentada</summary>

**Cálculos Passo a Passo:**
1. **Suporte conjunto:**
   $$\text{Suporte} = \frac{80}{1.000} = 0{,}08 \text{ (ou 8\%)}$$
2. **Confiança:**
   $$\text{Confiança} = \frac{\text{Suporte(Teclado, Mouse)}}{\text{Suporte(Teclado)}} = \frac{80}{200} = 0{,}40 \text{ (ou 40\%)}$$
   *(40% de quem comprou o teclado também levou o mouse!)*
3. **Lift:**
   $$\text{Suporte(Mouse)} = \frac{100}{1.000} = 0{,}10 \text{ (ou 10\%)}$$
   $$\text{Lift} = \frac{\text{Confiança}}{\text{Suporte(Mouse)}} = \frac{0{,}40}{0{,}10} = 4{,}0$$

**Conclusão:** 
O $\text{Lift} = 4{,}0$ (muito maior que 1!). Isso significa que quem compra o teclado tem **4 vezes mais chances** de comprar o mouse gamer do que um cliente médio da loja. Excelente oportunidade para criar um combo promocional!
</details>
