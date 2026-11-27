# Aula 03 — Redes Bayesianas (Bayesian Networks)

> 🧩 Módulo: **Algoritmos de Machine Learning**  
> 📍 Foco: Modelos Probabilísticos Gráficos (PGM), Grafos Acíclicos Direcionados (DAG), Tabelas de Probabilidade Condicional (CPT), Inferência Bayesiana e Raciocínio Sob Incerteza.

Enquanto o **Naive Bayes** (Aula 02) impõe a premissa extrema de que todas as variáveis preditoras são independentes entre si, as **Redes Bayesianas** superam essa limitação. Elas combinam a teoria dos grafos com o cálculo de probabilidades para modelar relações complexas de causa, efeito e dependência condicional entre múltiplas variáveis.

---

## 1. O que é uma Rede Bayesiana?

Uma Rede Bayesiana é um **Modelo Gráfico Probabilístico** composto por dois componentes fundamentais:

1. **Estrutura Qualitativa (Grafo Acíclico Direcionado - DAG):**
   - **Nós (Vértices):** Representam variáveis aleatórias (que podem ser discretas ou contínuas, observáveis ou latentes).
   - **Arestas Direcionadas (Setas):** Conectam um nó pai a um nó filho, indicando dependência estatística direta ou relação causal plausível ($A \to B$ significa que $A$ influencia diretamente $B$).
   - **Acíclico:** O grafo não pode conter loops ou ciclos direcionados (uma variável não pode ser causa e efeito de si mesma no mesmo instante).

2. **Componente Quantitativo (Tabelas de Probabilidade Condicional - CPTs):**
   - Para cada nó $X$, existe uma tabela $P(X \mid \text{Pais}(X))$ que especifica as probabilidades do nó para cada possível combinação de valores de seus nós pais.
   - Para nós sem pais (nós raízes), a CPT armazena apenas as probabilidades marginais a priori $P(X)$.

---

## 2. Fatoração da Distribuição Conjunta

Uma das maiores vantagens das Redes Bayesianas é a **redução drástica da dimensionalidade**.

Se tivéssemos 5 variáveis binárias, a distribuição conjunta completa exigiria $2^5 - 1 = 31$ parâmetros independentes. Em um sistema com dezenas de variáveis, isso geraria uma explosão combinatória impossível de calcular.

Com uma Rede Bayesiana, a probabilidade conjunta de todas as variáveis $X_1, X_2, \dots, X_n$ é expressa de forma compacta usando a regra da cadeia condicionada apenas pelos pais diretos:

$$P(X_1, X_2, \dots, X_n) = \prod_{i=1}^n P(X_i \mid \text{Pais}(X_i))$$

```
   [ Nublado ]
     /     \
    ▼       ▼
[ Regador ] [ Chuva ]
    \       /
     ▼     ▼
  [ Grama Molhada ]
```

Neste grafo clássico:
$$P(Nublado, Regador, Chuva, GramaMolhada) = P(Nublado) \cdot P(Regador \mid Nublado) \cdot P(Chuva \mid Nublado) \cdot P(GramaMolhada \mid Regador, Chuva)$$

---

## 3. Estruturas de Conexão e d-Separação

A topologia do grafo define as independências condicionais através de 3 padrões básicos de conexão entre 3 nós $A$, $B$ e $C$:

### 3.1 Conexão em Cadeia (Causal / Sequencial): $A \to B \to C$
- Exemplo: `Fumar (A)` $\to$ `Dano no Pulmão (B)` $\to$ `Tosse Crônica (C)`.
- Se o nó intermediário $B$ **não for conhecido**, $A$ e $C$ são dependentes.
- Se o nó intermediário $B$ **for observado (bloqueado)**, $A$ e $C$ tornam-se **condicionalmente independentes**: $P(C \mid A, B) = P(C \mid B)$. Saber se a pessoa fuma não agrega informação nova sobre a tosse se já sabemos o estado exato dos pulmões.

### 3.2 Conexão em Garfo (Causa Comum): $A \leftarrow B \to C$
- Exemplo: `Pressão Alta (A)` $\leftarrow$ `Estresse (B)` $\to$ `Insônia (C)`.
- $A$ e $C$ parecem correlacionados porque compartilham a causa $B$.
- Se a causa comum $B$ for conhecida, $A$ e $C$ tornam-se condicionalmente independentes.

### 3.3 Conexão em Colisor (Efeito Comum / V-Structure): $A \to C \leftarrow B$
- Exemplo: `Chuva (A)` $\to$ `Grama Molhada (C)` $\leftarrow$ `Regador Ligado (B)`.
- Inicialmente, $A$ e $B$ são **independentes** (o regador estar ligado não tem relação com a chuva).
- Porém, ao observar o colisor $C$ (saber que a grama está molhada), $A$ e $B$ tornam-se **dependentes**! Se olhamos a grama molhada e descobrimos que choveu muito, a probabilidade do regador ter sido ligado diminui. Esse fenômeno é conhecido como **"Explaining Away"** (descarte da causa concorrente).

### 3.4 O Cobertor de Markov (*Markov Blanket*)

Um dos conceitos teóricos mais elegantes das Redes Bayesianas é o **Markov Blanket**.

Para qualquer nó $X$ em um grafo Bayesiano, o seu Cobertor de Markov é formado estritamente por:
1. Seus **nós pais** diretos;
2. Seus **nós filhos** diretos;
3. Todos os **outros pais dos seus nós filhos** (cônjuges no grafo).

> 🛡️ **Propriedade Fundamental:**  
> Condicionado aos nós pertencentes ao seu Markov Blanket, o nó $X$ torna-se **completamente independente de todas as demais variáveis da rede inteira**! Em termos práticos de Machine Learning, para predizer o valor de $X$, nenhuma variável fora do seu cobertor de Markov contém qualquer informação preditiva adicional.

---

## 4. Tipos de Inferência em Redes Bayesianas

Uma vez construída e calibrada a rede, podemos realizar múltiplos tipos de perguntas probabilísticas:

1. **Inferência Diagnóstica (Dos efeitos para as causas):**  
   Observamos que a `Grama está Molhada`. Qual é a probabilidade de ter `Chovido`? ($P(Chuva \mid GramaMolhada = Sim)$).
2. **Inferência Preditiva (Das causas para os efeitos):**  
   Sabendo que o dia está `Nublado`, qual a probabilidade da `Grama ficar Molhada`?
3. **Inferência Intercausal:**  
   Como novas evidências sobre uma causa alteram a crença em outra causa concorrente para o mesmo efeito.

---

## 5. Aplicações no Mundo Real
- **Sistemas de Diagnóstico Médico:** Modelagem de doenças raras onde sintomas múltiplos compartilham causas patológicas.
- **Detecção de Fraude e Risco de Crédito:** Avaliação dinâmica do perfil do cliente com dados parciais.
- **Diagnóstico de Falhas Industriais:** Detecção de falhas mecânicas em aeronaves, veículos e turbinas de usinas elétricas.
