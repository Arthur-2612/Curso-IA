# Aula 03 — Tarefas de Machine Learning

## Introdução

Esta aula aborda um conceito fundamental para Machine Learning: os **tipos de tarefas** (ou tipos de processamento) que os algoritmos de ML podem executar.

O foco principal do curso está em **quatro tarefas principais**:

1. Classificação
2. Regressão
3. Agrupamento (Clustering)
4. Regras de Associação

Além dessas, existem outras tarefas que serão estudadas ao longo do curso:

- Detecção de anomalias
- Aprendizado por reforço
- Processamento de linguagem natural (PLN)
- Redes neurais*
- Redução de dimensionalidade e seleção de recursos
- Aprendizado semissupervisionado

> **Nota sobre redes neurais:** embora algumas literaturas citem redes neurais como um tipo de tarefa, na verdade elas são um **tipo de algoritmo** de machine learning, aplicado às tarefas de classificação, regressão, agrupamento e regras de associação — e não uma tarefa em si.

### Outras tarefas (resumo rápido)

| Tarefa | Descrição |
|---|---|
| Detecção de anomalias | Identificar padrões incomuns em um grande conjunto de dados |
| Aprendizado por reforço | O computador aprende por tentativa e erro |
| Processamento de linguagem natural | Processamento de texto/áudio, capaz de produzir texto ou áudio através de linguagem natural (ex.: modelos de geração de texto) |
| Redução de dimensionalidade / seleção de recursos | Reduzir ou aumentar a quantidade de atributos usados em um modelo |
| Aprendizado semissupervisionado | Fica "no meio do caminho" entre classificação e agrupamento |

---

## 1. Classificação

**Objetivo:** descrever ou prever um atributo especial chamado **classe**, que é um **dado categórico**.

- A classe é o atributo-alvo do problema (aquilo que queremos prever ou descrever).

### Usos possíveis

**Para descrição:**
- Ex.: descrever o tipo de asma de um paciente (intermitente, persistente leve, persistente moderada, persistente grave) com base nas características/sintomas.

**Para previsão:**
- Prever se uma transação é fraudulenta ou legítima, com base em dados do cliente, IP, valor, quantidade, etc.
- Descobrir a espécie de um animal.
- Prever uma doença.
- Classificar um tipo de fungo.

**Ponto-chave:** classificação sempre lida com **dados categóricos** como saída.

---

## 2. Regressão

Tem as mesmas características da classificação (atributos/características de entrada), porém o que se quer prever é um **atributo numérico**, e não mais categórico.

### Exemplo
- Prever o **preço de venda de um imóvel** com base no tamanho, localização e número de quartos.

**Resumo comparativo:**
- Classificação → prevê algo **categórico**
- Regressão → prevê algo **numérico**

---

## 3. Agrupamento (Clustering)

Diferente das anteriores, **não existe uma classe** a ser prevista (nem categórica, nem numérica).

**Objetivo:** criar grupos, agrupando os dados a partir de **características ou semelhanças matemáticas**, identificadas pelo próprio algoritmo de agrupamento.

### Aplicações
- Identificar grupos/segmentos de clientes para campanhas de marketing.
- Identificar acessos à rede que são tentativas de invasão.
- Categorizar novas espécies de animais ou plantas.

### Exemplo prático
Ao segmentar clientes, o algoritmo recebe as características de cada cliente e agrupa aqueles matematicamente semelhantes em segmentos (ex.: Segmento 1, Segmento 2, Segmento 3), sem que esses grupos existam previamente.

---

## 4. Regras de Associação

**Exemplo clássico:** em sites de e-commerce, "quem comprou este produto também comprou este outro".

**Como funciona:** a partir de listas de compras (itens adquiridos por cada cliente), o algoritmo encontra quais produtos têm maior probabilidade de serem consumidos juntos.

**Aplicações vão além do exemplo clássico:**
- Identificar padrões de compra.
- Prever a compra de um determinado produto.
- Analisar a fidelidade do cliente.

---

## Aprendizado Supervisionado x Não Supervisionado

Um conceito importante é se a técnica utilizada é **supervisionada** ou **não supervisionada**:

- **Supervisionada:** existe uma classe/referência (base) que permite avaliar e supervisionar a performance do modelo.
  - **Classificação** e **Regressão** são supervisionadas.

- **Não supervisionada:** não existe uma classe/referência prévia; é o próprio algoritmo que cria as divisões/grupos.
  - **Agrupamento** é não supervisionado, por natureza.

- **Regras de associação:** pode ser utilizada tanto em problemas **supervisionados** quanto **não supervisionados**, dependendo da aplicação:
  - Identificar padrões de compra → não supervisionado.
  - Prever a compra de um produto específico ou fidelidade do cliente → supervisionado.

### Tabela-resumo

| Tarefa | Tipo de saída | Supervisão |
|---|---|---|
| Classificação | Categórica | Supervisionado |
| Regressão | Numérica | Supervisionado |
| Agrupamento | Grupos (sem classe) | Não supervisionado |
| Regras de Associação | Padrões/associações | Pode ser ambos |

---

## Conclusão

As quatro tarefas centrais do curso — **classificação, regressão, agrupamento e regras de associação** — formam a base para entender como diferentes algoritmos de machine learning são aplicados a diferentes tipos de problema, dependendo do tipo de dado que se deseja prever (categórico, numérico) ou do objetivo (agrupar dados, encontrar associações).