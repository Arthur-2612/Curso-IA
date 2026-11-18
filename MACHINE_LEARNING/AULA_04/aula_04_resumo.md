# Aula 04 — Classificação, Avaliação de Performance e Pré-Processamento

> 🧩 Camada: **Machine Learning Clássico — Da Preparação dos Dados à Avaliação de Modelos**  
> 📍 Posição no curso: Depois de entender o que é aprendizado (Aula 01), como dados são estruturados (Aula 02) e quais são as tarefas fundamentais de ML (Aula 03), aqui entramos no núcleo prático da modelagem supervisionada: **como treinar, preparar os dados e medir a qualidade real de modelos de Classificação e Regressão**.

---

## Mapa Geral da Aula 04

Nesta aula reunimos cinco tópicos interligados que todo profissional de Machine Learning precisa dominar para construir modelos confiáveis:

1. **Classificação e Validação de Modelos:** Ciclo de treino, teste e validação; técnicas de particionamento (Hold-Out, K-Fold, Leave-One-Out); e o equilíbrio vital entre **Generalização, Overfitting e Underfitting**.
2. **Avaliação de Performance para Classificação:** Matriz de Confusão, Acurácia, Precisão, Recall (Sensibilidade), Especificidade, F1-Score, Curva ROC/AUC e o perigo de olhar apenas a acurácia em classes desbalanceadas.
3. **Avaliação de Performance para Regressão:** Como medir erros numéricos contínuos usando ME, MAE, RMSE, MPE e MAPE.
4. **Codificação de Categorias (*Categorical Encoding*):** Por que transformar texto em número; Label Encoding vs. One-Hot Encoding; e como fugir da *Dummy Variable Trap*.
5. **Dimensionamento de Características (*Feature Scaling*):** Por que colocar atributos na mesma escala; Padronização (*Z-Score*) vs. Normalização (*Min-Max*); e quando o dimensionamento não é necessário.

---

# Parte 1: Classificação e Validação de Modelos (PDF 4.1)

## 1.1 O que é Classificação?

Na tarefa de **Classificação**, nosso objetivo é **prever ou descrever a classe (rótulo categórico)** de um evento ou indivíduo a partir de seus atributos.

- **Estrutura típica:** Em uma tabela de dados, a classe geralmente ocupa a última coluna (o atributo-alvo ou *target*).
- **Exemplos práticos:**
  - *Detecção de Spam:* analisar palavras do e-mail e classificar em "Spam" ou "Não Spam".
  - *Aprovação de Crédito:* analisar renda e histórico e prever se o cliente será "Bom Pagador" ou "Inadimplente".
  - *Saúde:* analisar sintomas ou exames e classificar se um tumor é "Benigno" ou "Maligno".
  - *Previsão de Tempo:* "Vai chover" ou "Não vai chover".

### Exemplo Didático: Filtro de Spam Probabilístico
Imagine que um algoritmo analisa a frequência com que certas palavras aparecem em e-mails históricos:

| Palavra | Probabilidade de ser Spam | Probabilidade de Não ser Spam |
|---|---|---|
| oferta | 0,9 (90%) | 0,1 (10%) |
| ganhe | 0,8 (80%) | 0,2 (20%) |
| grátis | 0,7 (70%) | 0,3 (30%) |
| preço | 0,3 (30%) | 0,7 (70%) |

Se uma nova mensagem chega cheia de palavras como *"oferta"*, *"ganhe"* e *"grátis"*, o modelo combina essas probabilidades e classifica a mensagem como **Spam**.

---

## 1.2 O Ciclo de Treino, Validação e Teste

Nunca avaliamos um modelo com os mesmos dados em que ele aprendeu. É como entregar a um aluno a prova com o gabarito no dia anterior e dizer que ele tirou 10 — ele não aprendeu, apenas decorou.

Por isso, dividimos os dados em três etapas:

```
                  ┌───────────────────────────────┐
                  │        Dados Históricos       │
                  └──────────────┬────────────────┘
                                 │
         ┌───────────────────────┼───────────────────────┐
         ▼                       ▼                       ▼
 ┌───────────────┐       ┌───────────────┐       ┌───────────────┐
 │    TREINO     │       │   VALIDAÇÃO   │       │     TESTE     │
 │  (aprende os  │       │  (ajusta os   │       │ (avaliação    │
 │   padrões)    │       │hiperparâmetros│       │ final cega)   │
 └───────────────┘       └───────────────┘       └───────────────┘
```

1. **Treino:** O algoritmo lê os exemplos e aprende as regras/padrões internos para gerar o modelo.
2. **Validação:** Conjunto intermediário usado para afinar os hiperparâmetros (ajustes finos do algoritmo) e escolher o melhor modelo sem contaminar o teste.
3. **Teste:** Dados guardados a sete chaves até o fim. O modelo nunca os viu antes. Serve para simular o desempenho real em produção.

---

## 1.3 Estratégias de Divisão de Dados

### 1. Hold-Out (Divisão Simples)
- Divide os dados históricos em duas partes: geralmente **70% para Treino** e **30% para Teste** (ou 80%/20%).
- **Vantagem:** Muito rápido e computacionalmente leve.
- **Desvantagem:** Pode dar azar na divisão (uma amostra não representativa pode calhar de ir para o teste).

### 2. Validação Cruzada (*Cross-Validation*)
Divide os dados em vários pedaços menores para que todos os dados sejam usados tanto para treinar quanto para testar, reduzindo o viés de divisão.

- **K-Fold:**
  - O dataset é fatiado em $k$ partes de tamanho igual (ex.: $k = 5$ ou $k = 10$).
  - O modelo treina com $k - 1$ pedaços e testa no pedaço restante.
  - Esse processo se repete $k$ vezes, alternando o bloco de teste.
  - O resultado final é a **média** das $k$ avaliações.
- **Leave-One-Out (Deixe-Um-Fora):**
  - Caso extremo do K-Fold onde $k = N$ (número total de linhas).
  - Treina com todas as instâncias menos 1, e testa nessa única instância restante. Repete $N$ vezes.
  - Ótimo para datasets minúsculos, mas muito pesado computacionalmente.
- **Subamostragem (*Random Subsampling*):**
  - Seleção aleatória repetida de amostras de treino e teste $N$ vezes seguidas.

---

## 1.4 Generalização vs. Super Ajuste (*Overfitting*) vs. Sub Ajuste (*Underfitting*)

O objetivo supremo de qualquer algoritmo de Machine Learning é a **Generalização**: a capacidade do modelo de acertar dados novos que ele nunca viu antes.

```
       Sub Ajuste                   Bom Ajuste                  Super Ajuste
     (Underfitting)               (Generalização)               (Overfitting)
   
       o     o   o                  o     o   o                  o     o   o
         \                         /   \                       / \   / \   / \
          \                       /     \                     /   \_/   \_/   \
       o   \ o   o               o   o   \ o                 o   o     o
    Reta simples demais           Curva suave que            Linha tortuosa que decora
    Não aprende nem o treino      captura a tendência         cada ponto e o ruído
```

### 1. Super Ajuste (*Overfitting*)
- **O que é:** O modelo "decorou" os dados de treino com perfeição cirúrgica, mas tem um desempenho pífio em dados de teste ou em produção.
- **Sintoma clássico:** Acurácia de 99% no treino e 60% no teste.
- **Causas:**
  1. Modelo excessivamente complexo (muitos parâmetros ou regras detalhadas demais).
  2. Dataset pequeno (poucos exemplos para padrões complexos).
  3. Ruído e erros de digitação nos dados de treino que o modelo tentou memorizar.
  4. Seleção inadequada de atributos (muitas colunas irrelevantes).
  5. Ausência de validação cruzada.

### 2. Sub Ajuste (*Underfitting*)
- **O que é:** O modelo é simples demais e não consegue capturar nem os padrões básicos dos dados de treino.
- **Sintoma clássico:** Desempenho ruim tanto no treino quanto no teste.
- **Causas:**
  1. Modelo simples demais para o problema (ex.: tentar traçar uma reta para dados que seguem uma parábola).
  2. Dataset pequeno ou mal preparado.
  3. Falta de atributos informativos (as colunas não têm relação com a classe).
  4. Hiperparâmetros mal ajustados.

---

# Parte 2: Avaliação de Performance e Matriz de Confusão (PDF 4.2)

Quando o classificador faz suas previsões, como sabemos se ele foi bem?

## 2.1 A Matriz de Confusão

A **Matriz de Confusão** é uma tabela de contingência que cruza a **realidade** (o que o cliente realmente fez) com a **previsão** (o que o modelo achou que ele faria):

| | **Real Positivo (Ex: Bom Pagador)** | **Real Negativo (Ex: Mau Pagador)** |
|---|---|---|
| **Previsto Positivo** | **Verdadeiro Positivo (VP)** — *Acerto!* | **Falso Positivo (FP)** — *Erro Tipo I (Alarme falso)* |
| **Previsto Negativo** | **Falso Negativo (FN)** — *Erro Tipo II (Omisso perigoso)* | **Verdadeiro Negativo (VN)** — *Acerto!* |

### Exemplo dos Slides: Concessão de Crédito (10 Clientes)
- 5 clientes realmente bons pagadores (`good`) e 5 clientes maus pagadores (`bad`).
- O modelo classificou da seguinte forma:

```
                 Real: Good    Real: Bad
Previsto: Good       4             2
Previsto: Bad        1             3
```

- **VP = 4** (Eram bons pagadores e o modelo acertou).
- **VN = 3** (Eram maus pagadores e o modelo barrou com sucesso).
- **FP = 2** (Eram maus pagadores, mas o modelo previu que eram bons).
- **FN = 1** (Eram bons pagadores, mas o modelo previu que eram maus).
- **Total de instâncias = 10**.

---

## 2.2 As Métricas Derivadas da Matriz de Confusão

Com esses 4 valores, calculamos as métricas essenciais:

### 1. Acurácia (*Accuracy*)
- **Conceito:** A porcentagem geral de acertos do modelo sobre todas as previsões.
- **Fórmula:**
  $$\text{Acurácia} = \frac{VP + VN}{VP + VN + FP + FN} = \frac{4 + 3}{10} = 0,70 \ (70\%)$$
- **Interpretação:** O modelo acertou 70% de todos os casos avaliados.

### 2. Precisão (*Precision*)
- **Conceito:** De todos os casos que o modelo **disse que eram positivos**, quantos eram de fato positivos?
- **Fórmula:**
  $$\text{Precisão} = \frac{VP}{VP + FP} = \frac{4}{4 + 2} = \frac{4}{6} \approx 0,67 \ (67\%)$$
- **Interpretação:** Quando o modelo diz "este cliente é bom pagador", ele acerta em 67% das vezes. Foca no custo do Falso Positivo.

### 3. Recall / Sensibilidade / Taxa de Verdadeiros Positivos
- **Conceito:** De todos os casos que **eram realmente positivos na vida real**, quantos o modelo conseguiu encontrar?
- **Fórmula:**
  $$\text{Recall} = \frac{VP}{VP + FN} = \frac{4}{4 + 1} = \frac{4}{5} = 0,80 \ (80\%)$$
- **Interpretação:** O modelo foi capaz de capturar 80% de todos os bons pagadores reais. Foca no custo do Falso Negativo.

### 4. Especificidade (*Specificity*)
- **Conceito:** De todos os casos que **eram realmente negativos na vida real**, quantos o modelo identificou corretamente como negativos?
- **Fórmula:**
  $$\text{Especificidade} = \frac{VN}{VN + FP} = \frac{3}{3 + 2} = \frac{3}{5} = 0,60 \ (60\%)$$
  *(No slide 6 com outra matriz de 1 FP: $3 / (3 + 1) = 75\%$)*
- **Interpretação:** Mede a capacidade do modelo de rejeitar quem deve ser rejeitado.

### 5. F1-Score (Média Harmônica)
- **Conceito:** Média harmônica entre Precisão e Recall. É a métrica ideal quando precisamos de um equilíbrio entre as duas e não podemos sacrificar nem uma nem outra.
- **Fórmula:**
  $$\text{F1-Score} = 2 \times \frac{\text{Precisão} \times \text{Recall}}{\text{Precisão} + \text{Recall}} = 2 \times \frac{0,67 \times 0,80}{0,67 + 0,80} = \frac{1,072}{1,47} \approx 0,73$$
- **Interpretação:** Um valor de 0,73 indica um equilíbrio saudável entre a precisão das previsões positivas e a cobertura dos casos reais.

---

## 2.3 Curva ROC e AUC-ROC

- **Curva ROC (*Receiver Operating Characteristic*):** Gráfico que plota a **Taxa de Verdadeiros Positivos (Recall)** no eixo vertical contra a **Taxa de Falsos Positivos ($1 - \text{Especificidade}$)** no eixo horizontal, variando o limiar de decisão (*threshold*) de 0 a 1.
- **AUC-ROC (*Area Under Curve*):** A área sob essa curva.
  - Varia entre **0 e 1**.
  - **$\text{AUC} = 0,5$:** Equivale a jogar uma moeda (chute aleatório).
  - **$\text{AUC} = 1,0$:** Classificador perfeito (separa perfeitamente as duas classes sem cometer nenhum erro).
  - Quanto mais próximo de 1, melhor o poder de discriminação do modelo.

---

## 2.4 A Grande Armadilha: "Nunca Olhe Apenas a Acurácia!"

A aula traz dois alertas fundamentais:

### Alerta 1: Datasets Desbalanceados (Problema da Classe Rara)
Imagine um banco analisando 1.000 transações:
- 990 transações são **legítimas**.
- 10 transações são **fraudes** (classe rara).

Se você criar um modelo "burro" que sempre responde *"Legítima"* para todas as transações, veja o que acontece:
- **Acurácia: 99%** (ele acertou 990 de 1000). Parece incrível!
- **Recall de Fraude: 0%** (ele deixou passar 100% das fraudes). O banco vai à falência.

> ⚠️ **Lição de ouro:** Em problemas com classes desbalanceadas (fraude, defeito em fábrica, diagnóstico médico), a acurácia é uma métrica ilusória e perigosa. Use **Recall, F1-Score e AUC-ROC**!

### Alerta 2: Custos Assimétricos
- **Diagnóstico de doença grave:**
  - *Falso Positivo:* Dizer que um paciente saudável tem a doença. O médico pede um exame confirmatório e descobre que ele está são (custo baixo: um susto e um exame a mais).
  - *Falso Negativo:* Dizer que um paciente doente está saudável. Ele vai para casa sem tratamento e pode falecer (custo inestimável).
  - Aqui, precisamos priorizar o **Recall** máximo, mesmo que percamos um pouco de precisão!

### Alerta 3: Atributos Desconhecidos em Produção
Se no treino o modelo só viu dados das regiões *"Sul"*, *"Sudeste"*, *"Centro-Oeste"* e *"Norte"*, e de repente em produção chega uma requisição com *"Nordeste"*, o modelo pode falhar ou quebrar. É preciso tratar categorias novas no pipeline de produção.

---

# Parte 3: Avaliação de Performance para Regressão (PDF 4.5)

Na **Regressão**, o alvo a ser previsto é um **número contínuo** (ex.: preço de casa, temperatura, faturamento). Logo, não existe "acertou ou errou na mosca" como na classificação — o que medimos é a **magnitude e direção da diferença (erro) entre o valor previsto ($p_i$) e o valor real ($t_i$)**.

$$\text{Erro individual} = p_i - t_i$$

## 3.1 Métricas Dependentes de Escala (Expressas na Mesma Unidade do Problema)

| Métrica | Nome | Fórmula | O que mede e como interpretar |
|---|---|---|---|
| **ME** | *Mean Error* (Erro Médio) | $\frac{1}{n}\sum(p_i - t_i)$ | **Mede o Viés (*Bias*):** Pode ser positivo ou negativo. Ex.: $\text{ME} = -2$ significa que, em média, o modelo subestima os valores reais em 2 unidades. |
| **MAE** | *Mean Absolute Error* (Erro Médio Absoluto) | $\frac{1}{n}\sum \|p_i - t_i\|$ | **Mede o Erro Médio Puro:** Usa valor absoluto (ignora sinal). Sempre $\ge 0$. Ex.: $\text{MAE} = 3^\circ\text{C}$ significa que as previsões erram, em média, 3 graus para mais ou para menos. |
| **RMSE** | *Root Mean Squared Error* (Raiz do Erro Quadrático Médio) | $\sqrt{\frac{1}{n}\sum(p_i - t_i)^2}$ | **Penaliza Erros Grandes:** Como eleva as diferenças ao quadrado antes da média, erros grandes explodem o valor. Muito sensível a *outliers*. Ex.: $\text{RMSE} = 4$ unidades. |

---

## 3.2 Métricas Independentes de Escala (Expressas em Porcentagem %)

| Métrica | Nome | Fórmula | Interpretação Prática |
|---|---|---|---|
| **MPE** | *Mean Percentage Error* (Erro Percentual Médio) | $\frac{1}{n}\sum\left(\frac{p_i - t_i}{t_i} \times 100\right)$ | Mostra viés relativo em %. Ex.: $\text{MPE} = -5\%$ indica que o modelo subestima os valores reais em média 5%. |
| **MAPE** | *Mean Absolute Percentage Error* | $\frac{1}{n}\sum\left(\frac{\|p_i - t_i\|}{\|t_i\|}\right) \times 100$ | **A mais fácil de explicar para negócios:** Ex.: $\text{MAPE} = 8\%$ significa que o modelo erra, em média, 8% em relação ao valor verdadeiro. |

---

# Parte 4: Codificação de Categorias (*Categorical Encoding*) (PDF 4.7)

## 4.1 Por que Codificar?
Modelos de Machine Learning realizam operações de álgebra linear, matrizes e cálculo diferencial: **eles só entendem números**. Portanto, todo texto, categoria ou rótulo precisa ser convertido em números antes do treinamento.

As duas abordagens fundamentais são:

---

## 4.2 Label Encoding
Atribui um número inteiro sequencial para cada categoria distinta (normalmente em ordem alfabética).

| Cor Original | Tamanho Original | Cor Codificada (*Label*) | Tamanho Codificado (*Label*) |
|---|---|---|---|
| Vermelho | Pequeno | 0 | 0 |
| Verde | Médio | 1 | 1 |
| Azul | Grande | 2 | 2 |

### ⚠️ A Armadilha do Label Encoding:
O algoritmo de Machine Learning assume que **2 > 1 > 0**.
- Para **Tamanho** (Pequeno < Médio < Grande), isso faz todo o sentido, pois existe uma **ordem natural (dado ordinal)**.
- Para **Cor** (Azul = 2, Verde = 1, Vermelho = 0), isso é um erro grave! O modelo vai achar que *Azul é o dobro de Verde*, criando relações matemáticas inexistentes em dados nominais.

---

## 4.3 One-Hot Encoding (Variáveis *Dummy*)
Cria uma **nova coluna binária (0 ou 1)** para cada categoria única. A presença do item é marcada com `1` e a ausência com `0`.

| Cor Original | Cor_Azul | Cor_Verde | Cor_Vermelho |
|---|---|---|---|
| Vermelho | 0 | 0 | 1 |
| Verde | 0 | 1 | 0 |
| Azul | 1 | 0 | 0 |

### Os Desafios do One-Hot Encoding:
1. **Maldição da Dimensionalidade:** Se uma coluna de "Cidade" tem 5.000 municípios, o One-Hot criará 5.000 novas colunas, gerando uma matriz esparsa cheia de zeros, o que consome muita memória e causa *overfitting*.
2. **Dummy Variable Trap (Armadilha da Variável Dummy):**
   - Se um produto não é Vermelho (`0`) e não é Verde (`0`), nós já sabemos com 100% de certeza matemática que ele é Azul (`1`)!
   - Uma coluna pode ser prevista com precisão perfeita a partir das outras, gerando **multicolinearidade perfeita**.
   - **Solução:** Excluir uma das colunas criadas ($k-1$ colunas para $k$ categorias). Em Python/Pandas: `pd.get_dummies(..., drop_first=True)`.

---

## 4.4 Resumo de Decisão: Qual Usar?

| Cenário | Técnica Recomendada | Exemplo |
|---|---|---|
| Existe uma **ordem natural** (dados ordinais) | **Label Encoding** | Escolaridade (Fundamental, Médio, Superior); Cargo (Júnior, Pleno, Sênior) |
| **Sem ordem**, poucas categorias distintas (< 15-20) | **One-Hot Encoding** | Estado civil, Sexo, Tipo de pagamento, Cor |
| **Sem ordem**, mas com centenas ou milhares de categorias | Técnicas avançadas (*Target Encoding*, *Frequency Encoding*) | CEP, ID de produto, Cidade |

---

# Parte 5: Dimensionamento de Características (*Feature Scaling*) (PDF 4.8)

## 5.1 O Problema das Diferentes Escalas
Imagine um dataset imobiliário com as seguintes características:
- `Área da Casa`: varia de **1.500 a 2.500** metros quadrados.
- `Número de Quartos`: varia de **1 a 5**.

Para algoritmos que calculam distância geométrica (como KNN, SVM, K-Means) ou usam descida de gradiente (como Redes Neurais e Regressão Logística), uma variação de 50 metros na área é numericamente 50 vezes maior que ter 1 quarto a mais.
O modelo vai **ignorar os quartos** simplesmente porque os números da área são maiores!

O **dimensionamento** coloca todas as variáveis numéricas sob uma mesma regra de proporção.

---

## 5.2 As Duas Técnicas Principais

```
                  ┌──────────────────────────────────────────────┐
                  │        Dimensionamento Numérico              │
                  └──────────────┬───────────────────────────────┘
                                 │
                 ┌───────────────┴───────────────┐
                 ▼                               ▼
       ┌───────────────────┐           ┌───────────────────┐
       │   PADRONIZAÇÃO    │           │   NORMALIZAÇÃO    │
       │     (Z-Score)     │           │     (Min-Max)     │
       ├───────────────────┤           ├───────────────────┤
       │ Média = 0         │           │ Escala: [0, 1]    │
       │ Desvio Padrão = 1 │           │ Comprime valores  │
       │ Robusta a outlier │           │ Sensível a outlier│
       │ Padrão geral em ML│           │ Padrão para Redes │
       └───────────────────┘           └───────────────────┘
```

### 1. Padronização (*Z-Score Standardization*)
Subtrai a média ($\mu$) e divide pelo desvio padrão ($\sigma$):
$$X_p = \frac{X - \mu}{\sigma}$$

- **Propriedades:**
  - A nova média da coluna é **0** e o desvio padrão é **1**.
  - Pode gerar números negativos e positivos.
  - **Não é severamente afetada por outliers** (os pontos extremos mantêm suas distâncias relativas).
  - É a escolha **mais segura e recomendada por padrão** na maioria dos modelos de ML clássico.

### 2. Normalização (*Min-Max Scaling*)
Comprime os dados para uma faixa estritamente delimitada entre **0 e 1**:
$$X_n = \frac{X - X_{min}}{X_{max} - X_{min}}$$

- **Propriedades:**
  - Garante valores estritamente entre 0 e 1 (ou -1 e 1).
  - Muito utilizada em **Processamento de Imagens** (pixels de 0 a 255 normalizados para 0 a 1) e em **Redes Neurais Artificiais (RNA)**.
  - **Muito sensível a outliers:** Se houver um valor atípico gigantesco, todos os outros pontos serão esmagados perto de 0.

---

## 5.3 Quando NÃO Dimensionar?
- **Árvores de Decisão, Random Forest e Gradient Boosting (XGBoost/LightGBM):** NÃO precisam de escala! Elas dividem os dados avaliando apenas se um atributo é maior ou menor que um limiar ($X_i > c$), independentemente da escala numérica.
- **Colunas binárias de One-Hot Encoding:** Já são 0 ou 1, portanto não devem ser padronizadas.

---

# Exemplo Completo em Python: Da Teoria à Prática

O código abaixo é simples, limpo e direto. Ele implementa **tudo o que foi visto na aula**:
1. Criação de um dataset com variáveis categóricas e numéricas.
2. Codificação categórica com One-Hot Encoding (`pd.get_dummies` com `drop_first=True`).
3. Divisão em Treino e Teste (Hold-Out).
4. Padronização de variáveis numéricas (`StandardScaler`).
5. Treinamento de um classificador e avaliação completa (Matriz de Confusão, Acurácia, Precisão, Recall e F1-Score).
6. Demonstração das métricas de Regressão (MAE, RMSE, MAPE).

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    root_mean_squared_error,
    mean_absolute_percentage_error
)

# ==============================================================================
# 1. CRIANDO DADOS DE EXEMPLO (CONCESSÃO DE CRÉDITO)
# ==============================================================================
# Temos features numéricas (idade, renda), categóricas (historico) e o alvo (aprovado)
data = {
    'idade': [25, 45, 35, 52, 23, 40, 60, 31, 29, 48],
    'renda': [2500, 7000, 4800, 12000, 1800, 6200, 9500, 3100, 2900, 8000],
    'historico_credito': ['ruim', 'bom', 'bom', 'bom', 'ruim', 'bom', 'bom', 'ruim', 'ruim', 'bom'],
    'aprovado': [0, 1, 1, 1, 0, 1, 1, 0, 0, 1]  # 1 = Bom (aprovado), 0 = Ruim (reprovado)
}
df = pd.DataFrame(data)
print("--- Dataset Original ---")
print(df)

# ==============================================================================
# 2. ENCODING CATEGÓRICO (One-Hot Encoding sem armadilha da dummy)
# ==============================================================================
# Convertemos 'historico_credito' em coluna numérica binária
df_encoded = pd.get_dummies(df, columns=['historico_credito'], drop_first=True)
print("\n--- Após One-Hot Encoding (drop_first=True) ---")
print(df_encoded)

# Separando X (atributos) e y (classe alvo)
X = df_encoded.drop(columns=['aprovado'])
y = df_encoded['aprovado']

# ==============================================================================
# 3. DIVISÃO EM TREINO E TESTE (HOLD-OUT)
# ==============================================================================
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.30, random_state=42
)

# ==============================================================================
# 4. DIMENSIONAMENTO DE CARACTERÍSTICAS (FEATURE SCALING COM Z-SCORE)
# ==============================================================================
# Padronizamos apenas as colunas numéricas de escala contínua (idade e renda)
scaler = StandardScaler()
colunas_numericas = ['idade', 'renda']

# Ajustamos no treino e aplicamos no teste (evitando vazamento de dados)
X_treino[colunas_numericas] = scaler.fit_transform(X_treino[colunas_numericas])
X_teste[colunas_numericas] = scaler.transform(X_teste[colunas_numericas])

# ==============================================================================
# 5. TREINAMENTO DO CLASSIFICADOR E AVALIAÇÃO DE PERFORMANCE
# ==============================================================================
modelo = LogisticRegression()
modelo.fit(X_treino, y_treino)

# Previsões nos dados de teste
y_pred = modelo.predict(X_teste)

print("\n--- Avaliação de Classificação ---")
cm = confusion_matrix(y_teste, y_pred)
print("Matriz de Confusão:")
print(cm)
print(f"Acurácia:   {accuracy_score(y_teste, y_pred):.2f}")
print(f"Precisão:   {precision_score(y_teste, y_pred, zero_division=0):.2f}")
print(f"Recall:     {recall_score(y_teste, y_pred, zero_division=0):.2f}")
print(f"F1-Score:   {f1_score(y_teste, y_pred, zero_division=0):.2f}")

# ==============================================================================
# 6. DEMONSTRAÇÃO PRÁTICA DAS MÉTRICAS DE REGRESSÃO
# ==============================================================================
# Supondo valores reais de salários e valores previstos por um modelo de regressão
valores_reais = np.array([3000.0, 4500.0, 6000.0, 8000.0])
valores_previstos = np.array([3200.0, 4300.0, 6500.0, 7800.0])

mae = mean_absolute_error(valores_reais, valores_previstos)
rmse = root_mean_squared_error(valores_reais, valores_previstos)
mape = mean_absolute_percentage_error(valores_reais, valores_previstos)

print("\n--- Avaliação de Regressão ---")
print(f"MAE  (Erro Médio Absoluto): R$ {mae:.2f}")
print(f"RMSE (Raiz do Erro Quadrático Médio): R$ {rmse:.2f}")
print(f"MAPE (Erro Percentual Médio): {mape * 100:.2f}%")
```

---

## ⚠️ Confusões Comuns na Aula 04

| Dúvida / Confusão | Resposta Clara |
|---|---|
| **"Posso usar acurácia para medir detector de fraude ou câncer?"** | **NÃO!** Em classes raras, a acurácia mascara o fracasso do modelo. Use **Recall** (quantos casos reais foram pegos) e **F1-Score**. |
| **"Precisão e Recall são a mesma coisa?"** | **Não.** Precisão foca nos falsos positivos (o modelo diz que é e não é). Recall foca nos falsos negativos (o caso real escapou do modelo). |
| **"Devo fazer One-Hot Encoding em tudo?"** | **Não.** Para atributos ordinais (com ordem natural) use Label/Ordinal Encoding. Para colunas com milhares de categorias, One-Hot causa explosão de colunas (*curse of dimensionality*). |
| **"Árvores de decisão precisam de Normalização ou Padronização?"** | **Não.** Algoritmos baseados em árvores (Decision Tree, Random Forest) são imunes à escala dos atributos. |
| **"Qual a diferença entre MAE e RMSE?"** | O **MAE** trata todos os erros proporcionalmente. O **RMSE** eleva ao quadrado e penaliza violentamente grandes desvios e *outliers*. |

---

## Resumo em Tópicos

- **Classificação:** Previsão de atributos categóricos. Sempre valide com dados separados (**Treino/Teste** ou **K-Fold Cross-Validation**).
- **Overfitting vs. Underfitting:** O modelo ideal deve **generalizar** bem. Overfitting decorou o treino; underfitting não aprendeu o suficiente.
- **Matriz de Confusão:** Base de todas as métricas clássicas ($VP, VN, FP, FN$).
- **Métricas de Regressão:** $ME$ (viés), $MAE$ (magnitude média do erro), $RMSE$ (sensível a erros graves), $MAPE$ (erro percentual para negócios).
- **Encoding:** Algoritmos só entendem números. Use **One-Hot Encoding** para categorias sem ordem (com `drop_first=True`) e **Label Encoding** para variáveis ordinais.
- **Scaling:** **Padronização (Z-Score)** aproxima média 0 e desvio 1 (robusta a outliers). **Normalização (Min-Max)** fixa em $[0, 1]$ (usada em imagens e redes neurais).

---

## 🎯 Exercício Prático Sugerido

1. Suponha que você treinou um modelo de detecção de spam e obteve a seguinte matriz de confusão:
   - $VP = 80$ (Spams detectados corretamente)
   - $FP = 10$ (E-mails legítimos marcados como spam por engano)
   - $FN = 20$ (Spams que passaram batido e foram para a caixa de entrada)
   - $VN = 890$ (E-mails legítimos entregues corretamente)
2. Calcule manualmente a **Acurácia**, a **Precisão** e o **Recall** desse filtro.
3. Se o e-mail fosse uma mensagem corporativa ultra importante da diretoria, qual métrica você mais desejaria manter alta para evitar que um e-mail bom fosse para o lixo? *(Dica: Pense em qual erro gera o descarte do e-mail bom).*
