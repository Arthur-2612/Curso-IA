# Aula 05 — Random Forest e Aprendizado em Grupo (Ensemble Learning)

> 🧩 Módulo: **Algoritmos de Machine Learning**  
> 📍 Foco: Métodos Ensemble, Sabedoria das Massas, Bagging (Bootstrap Aggregating), Random Forest, Subamostragem de Atributos, Erro Out-of-Bag (OOB) e Importância das Variáveis (*Feature Importance*).

Na Aula 04, vimos que as Árvores de Decisão individuais sofrem de um grave problema: **alta variância** (pequenas mudanças nos dados geram árvores completamente diferentes e propensas a overfitting). A solução para esse desafio é o **Ensemble Learning** (Aprendizado Baseado em Grupos), cuja principal estrela é o algoritmo **Random Forest** (Florestas Aleatórias).

---

## 1. O Princípio dos Métodos Ensemble: A Sabedoria das Massas

O princípio fundamental do Ensemble afirma que:
> *A combinação das decisões de vários modelos preditivos simples ("aprendizes fracos" ou weak learners) quase sempre supera o desempenho de qualquer modelo individual complexo.*

Para que um ensemble funcione com máxima eficácia, dois fatores são estritamente necessários:
1. **Precisão individual:** Cada modelo isolado deve ser pelo menos ligeiramente melhor que um chute aleatório (acurácia > 50%).
2. **Diversidade estatística:** Os erros dos modelos devem ser descorrelacionados. Se todas as árvores cometerem exatamente o mesmo erro, o comitê não aprenderá nada novo.

```
                  ┌───────── Modelo 1 ─────────► Previsão A ┐
                  │                                         │
Conjunto de Dados ┼───────── Modelo 2 ─────────► Previsão B ┼──► Voto da Maioria ──► DECISÃO FINAL
                  │                                         │    (ou Média)
                  └───────── Modelo N ─────────► Previsão A ┘
```

---

## 2. Bagging: Bootstrap Aggregating

O **Bagging** é a técnica base por trás do Random Forest. Ele introduz diversidade através de duas etapas:

1. **Bootstrap (Amostragem com Reposição):**  
   Dado um conjunto de dados original com $N$ linhas, criamos $B$ subconjuntos de tamanho $N$ sorteando linhas aleatoriamente **com reposição**.
   - A probabilidade de um dado registro individual NÃO ser sorteado em uma extração é de $(1 - 1/N)$.
   - Em $N$ sorteios independentes, a probabilidade do registro ficar completamente de fora de toda a amostra bootstrap converge para o limite de Euler:
     $$\lim_{N \to \infty} \left(1 - \frac{1}{N}\right)^N = \frac{1}{e} \approx 0.3679 \quad (36.8\%)$$
   - Logo, **cerca de 63.2% dos dados originais** compõem o subconjunto de treino da árvore, enquanto os **36.8% restantes** formam o conjunto de validação **Out-of-Bag (OOB)**!

2. **Aggregating (Agregação de Resultados):**  
   Treina-se um modelo independente em cada amostra bootstrap em paralelo. No momento da predição:
   - Em **Classificação**: aplica-se o **voto majoritário** das árvores.
   - Em **Regressão**: calcula-se a **média aritmética** das predições.

---

## 3. O Diferencial do Random Forest: Seleção Aleatória de Atributos

O que torna uma *Random Forest* superior a um simples Bagging de árvores normais?  
**A aleatorização das features (Random Subspace Method):**

Em uma árvore tradicional, o algoritmo sempre busca a melhor divisão testando **todas** as $p$ variáveis disponíveis. Se houver uma variável muito dominante, todas as árvores a colocarão na raiz, tornando as árvores muito parecidas entre si (altamente correlacionadas).

No **Random Forest**:
- A cada nova divisão de nó, o algoritmo é forçado a escolher a melhor divisão entre um **subconjunto aleatório de features**.
- Por padrão:
  - Para **Classificação**: $\sqrt{p}$ atributos aleatórios são considerados.
  - Para **Regressão**: $p / 3$ atributos aleatórios são considerados.
- Isso descorrela as árvores! Árvores diferentes aprendem a olhar para aspectos diferentes do problema.

---

## 4. Avaliação Out-of-Bag (OOB Error)

Uma propriedade notável do Random Forest é que ele possui um mecanismo nativo de validação que dispensa a separação de um conjunto de teste ou validação cruzada:

- Como cerca de 36.8% dos dados ficam de fora de cada árvore individual (amostras OOB), podemos usar essas amostras não vistas para avaliar cada árvore.
- O **Score OOB** mede a acurácia do modelo agregando as predições de cada registro apenas pelas árvores que **não** o utilizaram durante o treino.
- Estudos comprovam que a estimativa de erro OOB é tão confiável quanto a validação cruzada $k$-fold!

---

## 5. Importância das Características (*Feature Importance*)

O Random Forest fornece uma métrica natural para medir quais variáveis são mais relevantes para o negócio:

- **Redução Média de Impureza (MDI / Mean Decrease Impurity):**  
  Mede o quanto a impureza de Gini (ou a variância) é reduzida globalmente toda vez que uma determinada variável é usada para dividir um nó, ponderada pela proporção de amostras que passam por aquele nó e calculada através de todas as árvores da floresta.
- Permite identificar variáveis irrelevantes ou redundantes para descarte (*Feature Selection*).

---

## 6. Bagging vs. Boosting: O Cenário dos Ensembles

| Critério | Bagging (ex: Random Forest) | Boosting (ex: XGBoost, LightGBM) |
| :--- | :--- | :--- |
| **Treinamento** | Totalmente em **paralelo** (árvores independentes) | Rigorosamente em **série** (cada árvore corrige a anterior) |
| **Objetivo principal** | **Reduzir a variância** (combate o overfitting) | **Reduzir o viés** (combate o underfitting) |
| **Sensibilidade a ruído** | Muito robusto a outliers e ruído | Sensível a outliers (pode superajustar aos erros difíceis) |
| **Ajuste de hiperparâmetros** | Fácil; raramente sofre com excesso de árvores | Requer sintonia fina minuciosa (learning rate, profundidade) |

---

## 7. Principais Hiperparâmetros do Random Forest no Scikit-Learn

- `n_estimators`: Quantidade de árvores na floresta (padrão: 100). Mais árvores reduzem variância sem risco de overfitting adicional.
- `max_features`: Número de variáveis aleatórias sorteadas por nó (`'sqrt'` para classificação, `1.0` ou `p/3` para regressão).
- `max_depth`: Limite de profundidade de cada árvore individual para podar o comitê.
- `oob_score`: Se `True`, avalia automaticamente o erro out-of-bag sem precisar de validação cruzada.
- `n_jobs`: Número de núcleos da CPU usados no treino (`-1` para utilizar todos os núcleos em paralelo).
