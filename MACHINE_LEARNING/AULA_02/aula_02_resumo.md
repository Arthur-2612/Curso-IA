# Aula 02 — Estrutura de Dados em Machine Learning

> 🧩 Camada: **Machine Learning clássico**
> 📍 Posição no curso: continuação direta da Aula 01. Se lá aprendemos *que* a máquina aprende com dados, aqui aprendemos *como esses dados são organizados* para virar um modelo. Esse vocabulário (atributo, instância, classe) é usado literalmente até no fim do curso — inclusive quando textos viram matrizes numéricas em NLP/LLMs, como a própria aula adianta.

Aula conceitual, ainda sem código — mas agora entrando no vocabulário técnico que vai aparecer em praticamente toda função do `scikit-learn`, `pandas` etc. a partir da próxima seção.

---

## 1. Dados tabulares: o formato padrão de Machine Learning

A aula reforça um ponto estrutural importante: **Machine Learning trabalha majoritariamente com dados tabulares** — linhas e colunas, como uma planilha.

> 💡 Isso vale até para dados que *não parecem* tabulares, como texto. A aula adianta: mesmo em NLP, o texto acaba sendo transformado em **matrizes numéricas** antes de ser processado por um modelo. Guarde essa ideia — é o gancho direto para quando você chegar em *embeddings*, mais à frente no curso: um texto vira uma tabela de números para a máquina conseguir "entender".

### Exemplo usado na aula: concessão de crédito

| Idade | Renda | Histórico de crédito | Valor do empréstimo | Classe |
|---|---|---|---|---|
| 35 | 4500 | Bom | 10000 | Aprovado |
| 22 | 1800 | Ruim | 5000 | Reprovado |
| 41 | 7200 | Bom | 20000 | Aprovado |

---

## 2. Os três conceitos centrais de um dataset

### 2.1 Atributo (também: dimensão ou característica) → **coluna**

É cada **coluna** da tabela. Representa uma característica do que está sendo modelado.

- No exemplo: `idade`, `renda`, `histórico de crédito`, `valor do empréstimo`.
- Os atributos **mudam de negócio para negócio**: um modelo de evasão escolar vai ter atributos diferentes de um modelo de diagnóstico médico ou de concessão de crédito. O conceito é genérico; o conteúdo é específico do problema.

### 2.2 Instância → **linha**

É cada **linha** da tabela — uma ocorrência real, algo que de fato aconteceu e foi registrado nos dados.

- No exemplo: cada linha é **um cliente** que teve (ou não) o crédito aprovado.

### 2.3 Classe → **atributo especial (o alvo da previsão)**

A **classe** é um atributo, mas com um papel diferente dos demais: é o que o modelo tem como **objetivo prever ou descrever**.

- No exemplo: a coluna que diz se o crédito foi *aprovado* ou *reprovado*.
- O nome da coluna não precisa literalmente ser "classe" — poderia se chamar `concessao_credito`, por exemplo. Mas é uma convenção comum em datasets já preparados para ML chamá-la de `classe` ou `class`.
- Esse conceito antecipa a técnica chamada **classificação**, que será estudada em detalhe depois: o objetivo dela é justamente prever o valor dessa coluna especial para novos dados.

> 💡 **Analogia:** pense numa prova de vestibular. Os **atributos** são as respostas que você deu em cada questão; a **instância** é a prova de um aluno específico; a **classe** é o resultado final — "aprovado" ou "reprovado". O modelo de ML tenta aprender o padrão entre as respostas (atributos) e o resultado (classe) olhando para milhares de provas já corrigidas (instâncias).

---

## 3. Tipos de dado (do ponto de vista de Machine Learning)

⚠️ Atenção: isso **não é a mesma classificação de tipos de dado de banco de dados** (int, varchar, date...). Em ML, a divisão relevante é conceitual e afeta diretamente como o algoritmo processa a informação:

| Tipo | O que é | Exemplo na tabela |
|---|---|---|
| **Numérico** | Valores quantitativos, mensuráveis | `idade`, `renda`, `valor do empréstimo` |
| **Categórico** | Valores que representam categorias/rótulos | `histórico de crédito` (bom/ruim), `classe` (aprovado/reprovado) |

Isso importa porque:

- O **tratamento matemático** de um atributo numérico é diferente do tratamento de um atributo categórico (algoritmos fazem contas — "categoria" precisa virar número de algum jeito, mas de forma que faça sentido).
- Essa diferença se aplica tanto a **atributos comuns** quanto à **classe** — ou seja, também existem problemas de classe numérica (que vira outro tipo de problema, regressão) e classe categórica (classificação).

### Transformações entre os tipos (adiantamento)

A aula cita duas operações que serão detalhadas no pré-processamento de dados:

- **Discretização**: transformar um atributo **numérico em categórico** (ex.: `idade` → faixas como "jovem", "adulto", "idoso").
- **Transformação numérica**: transformar um atributo **categórico em numérico** (ex.: `histórico de crédito` "bom/ruim" → `1`/`0`).

Essas transformações ainda não são explicadas em detalhe — a aula sinaliza que isso vem depois, no pré-processamento, e é normal.

---

## ⚠️ Confusões comuns

| Termo | Não confundir com |
|---|---|
| **Atributo** ("feature" em inglês) | Não é o mesmo que "dado" no sentido genérico — é especificamente uma coluna/característica |
| **Classe** | É um atributo, mas **não é qualquer atributo** — é o atributo-alvo que o modelo tenta prever |
| **Tipo de dado em ML** (numérico/categórico) | **Não é** o tipo de dado de banco de dados (int, varchar). É sobre como o valor deve ser matematicamente tratado pelo algoritmo |
| **Instância** | Não confundir com "atributo" — instância é linha (um caso concreto), atributo é coluna (uma característica) |

---

## Resumo em tópicos

- Dados de ML são majoritariamente **tabulares** (linhas × colunas) — inclusive texto acaba virando matriz numérica em algum momento.
- **Atributo** (feature/dimensão/característica) = coluna. Varia conforme o negócio modelado.
- **Instância** = linha. Representa um caso/evento real registrado.
- **Classe** = atributo especial, o alvo que o modelo tenta prever (ex.: aprovado/reprovado).
- Dados podem ser **numéricos** ou **categóricos** — e essa distinção afeta o tratamento matemático, tanto para atributos comuns quanto para a classe.
- É possível converter entre os dois tipos: **discretização** (numérico → categórico) e o caminho inverso (categórico → numérico), assunto do pré-processamento.

## 💻 Laboratório Prático em Python

> 💡 **Código Prático Separado:** O exemplo executável que demonstra na prática a criação de DataFrames, inspeção de atributos e a separação entre Matriz $X$ e Vetor $y$ está no arquivo **[aula_02_exemplo.py](file:///c:/Users/arthur.silva/Downloads/Curso-IA/MACHINE_LEARNING/AULA_02/aula_02_exemplo.py)** na mesma pasta.
>
> Para executar no terminal:
> ```bash
> python MACHINE_LEARNING/AULA_02/aula_02_exemplo.py
> ```
> O script exemplifica como cada tipo de dado (nominal, ordinal, discreto, contínuo) é manipulado no `pandas` e estruturado para alimentar algoritmos de ML.

---

## 🎯 Exercício prático sugerido

Pegue o exemplo que você mesmo criou no exercício da Aula 01 (aquela decisão do seu trabalho que vira problema de ML) e agora detalhe:

1. Liste os **atributos** (colunas) que você usaria, e classifique cada um como **numérico** ou **categórico**.
2. Defina qual seria a **classe** (o que você quer prever) — ela é numérica ou categórica?
3. Escreva um exemplo de **instância** (uma linha completa e hipotética desse dataset).

Isso já deixa seu problema praticamente pronto para virar um `DataFrame` de `pandas` quando o curso entrar na parte de código.