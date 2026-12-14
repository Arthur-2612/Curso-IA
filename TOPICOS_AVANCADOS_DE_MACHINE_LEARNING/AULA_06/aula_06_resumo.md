# Aula 06 — Classificação Multilabel e Métricas para Multilabel

> 🧩 Módulo: **Tópicos Avançados de Machine Learning**  
> 📍 Foco: Binária vs. Multiclasse vs. Multilabel, Transformação de Problema (Binary Relevance, Classifier Chains, Label Powerset), Algoritmos Adaptados (ML-kNN, AdaBoost.MH, Clare), Exact Match e Hamming Loss / Hamming Distance.

Diferente da classificação tradicional — onde cada instância pertence a exatamente **uma** classe —, na **Classificação Multilabel** uma mesma instância pode possuir **múltiplos rótulos simultaneamente**.

---

## 1. Binária vs. Multiclasse vs. Multilabel (`6.1.ClassificacacaoMultilabel.pdf`)

| Tipo de Classificação | Lógica | Exemplo | Saída |
| :--- | :---: | :--- | :--- |
| **Binária** | $A$ **OU** $B$ | Crédito: `Bom` ou `Mau` | 1 coluna binária ($Y_1$) |
| **Multiclasse** | $A$ **OU** $B$ **OU** $C$ | Iris: `Setosa`, `Versicolor` ou `Virginica` | 1 coluna com $K$ classes mutuamente exclusivas |
| **Multilabel** | $A$ **E/OU** $B$ **E/OU** $C$ | Música (`Musica.csv`): `Relaxante` **E** `Calma` **E** `Encantadora` | $L$ colunas binárias ($Y_1, Y_2, \dots, Y_L$) |

No dataset real da aula (`Musica.csv`, com 592 músicas e 77 colunas), cada música possui atributos acústicos ($X_1 \dots X_n$) e 6 rótulos emocionais simultâneos (`amazed-suprised`, `happy-pleased`, `relaxing-clam`, `quiet-still`, `sad-lonely`, `angry-aggresive`).

---

## 2. Estratégias para Resolver Problemas Multilabel

Existem duas grandes famílias de abordagens:

### 2.1 Transformação de Problema (*Dados adaptados ao classificador*)
Converte o problema multilabel em um ou mais problemas clássicos (binários ou multiclasse):

1. **Binary Relevance (BR):**  
   Treina **$L$ classificadores binários independentes**, um para cada rótulo ($X \to Y_1$, $X \to Y_2$, ..., $X \to Y_L$).
   - *Vantagem:* Simples e paralelizável.
   - *Limitação:* Ignora a correlação entre rótulos (ex.: uma música `Calma` raramente é `Agitada`).

2. **Classifier Chains (CC):**  
   Treina $L$ classificadores em **cadeia sequencial**: o classificador 1 prevê $Y_1$ usando $X$; o classificador 2 prevê $Y_2$ usando $[X, Y_1]$; o classificador 3 prevê $Y_3$ usando $[X, Y_1, Y_2]$, e assim por diante.
   - *Vantagem:* Captura dependências entre rótulos!
   - *Cuidado:* Sensível à ordem da cadeia (costuma-se usar ensembles de cadeias).

3. **Label Powerset (LP):**  
   Transforma cada **combinação única** de rótulos observada no treino em uma nova classe única (`C1`, `C2`, `C3`, ...) e resolve como um problema **multiclasse** tradicional.
   - *Vantagem:* Modela explicitamente todas as correlações conjuntas.
   - *Limitação:* Crescimento exponencial de classes ($2^L$) e incapacidade de prever combinações inéditas.

### 2.2 Algoritmos Adaptados (*Classificador adaptado aos dados*)
Algoritmos modificados internamente para lidar diretamente com saídas multilabel:
- **ML-kNN** (*Multi-Label k-Nearest Neighbors*)
- **AdaBoost.MH**
- **Clare (C4.5 adaptado)**

---

## 3. Métricas de Avaliação para Multilabel (`6.2.Metricas para Multilabel.pdf`)

Métricas convencionais precisam ser adaptadas porque uma previsão pode acertar **parte** dos rótulos de uma instância:

### 3.1 Exact Match Ratio (*Subset Accuracy*)
Métrica rigorosa ("tudo ou nada"): a instância só é considerada correta se **todos os $L$ rótulos** previstos forem idênticos aos reais:

$$\text{Exact Match} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(\hat{\mathbf{y}}_i = \mathbf{y}_i)$$

No exemplo dos slides (5 amostras × 4 rótulos): 2 linhas foram previstas perfeitamente → $\text{Exact Match} = \frac{2}{5} = 0{,}40$ (40%).

### 3.2 Distância de Hamming e Hamming Loss
- **Hamming Distance:** Quantidade de posições (rótulos) em que há divergência entre o valor real e o previsto.
- **Hamming Loss ($H_l$):** Fração de rótulos previstos incorretamente sobre o total de rótulos ($N \times L$):

$$H_l = \frac{1}{N \cdot L} \sum_{i=1}^{N} \sum_{j=1}^{L} \mathbb{I}(\hat{y}_{i,j} \neq y_{i,j})$$

No exemplo dos slides (4 erros em $5 \times 4 = 20$ rótulos):
$$H_l = \frac{4}{20} = 0{,}20$$

> 🎯 **Interpretação do Hamming Loss:** Varia entre **0 e 1**, e **quanto mais próximo de 0, melhor** (0 = nenhum rótulo errado).

---

## 4. Laboratório Prático

Execute o script desta aula (reproduzindo o cálculo de Exact Match / Hamming Loss dos slides e comparando Binary Relevance, Classifier Chains e Label Powerset na base real `Musica.csv`):

```bash
python TOPICOS_AVANCADOS_DE_MACHINE_LEARNING/AULA_06/aula_06_exemplo.py
```

Consulte também o notebook original `Multilabel.ipynb`.

> 💡 **Dica prática:** Além de *Exact Match* e *Hamming Loss*, acompanhe também `F1-Micro` e `F1-Macro` para avaliar o equilíbrio entre rótulos frequentes e raros.
