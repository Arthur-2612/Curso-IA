# Aula 07 — Datasets Desbalanceados

> 🧩 Módulo: **Tópicos Avançados de Machine Learning**  
> 📍 Foco: Problemas de Classes Desbalanceadas, Armadilha da Acurácia, Estratégias de Solução, Undersampling, Oversampling, Algoritmo SMOTE e Penalização de Classes (`class_weight`).

Em grande parte dos problemas reais de alto impacto, a classe de interesse é **muito mais rara** do que a classe normal (`7.1.datasets desbalanceados.pdf`):
- A maioria das transações financeiras **não** são fraudulentas.
- A maioria dos pacientes **não** estão doentes.
- A maioria dos clientes **não** vai cancelar o serviço (*churn*).
- A maioria dos acessos à rede **não** são ataques cibernéticos.

---

## 1. Por que o Desbalanceamento é Perigoso?

Se 99% das transações são legítimas e apenas 1% são fraudes, um modelo "preguiçoso" que sempre prevê `"Não é fraude"` atinge **99% de acurácia**, mas tem **0% de Recall na classe de fraude** — sendo completamente inútil para o negócio!

---

## 2. As 5 Estratégias de Solução (`7.1.datasets desbalanceados.pdf`)

1. **Coletar dados de forma balanceada:** Quando possível na origem da coleta.
2. **Amostragem estratificada e balanceada:** Havendo dados em abundância, selecionar amostras equilibradas mantendo a representatividade.
3. **Usar métricas de avaliação apropriadas:** Substituir a acurácia global por **Recall**, **Precision**, **F1-Score**, **ROC-AUC** e **PR-AUC** (*Precision-Recall AUC*).
4. **Penalizar erros na classe minoritária:** Usar algoritmos sensíveis ao custo / pesos de classe (ex.: `class_weight="balanced"` no Scikit-Learn).
5. **Reamostragem (Gerar ou Remover dados):** Balancear o conjunto de **treino** via *Undersampling* ou *Oversampling*.

---

## 3. Undersampling vs. Oversampling

| Técnica | Como funciona? | Prós | Contras |
| :--- | :--- | :--- | :--- |
| **Undersampling** | **Exclui** instâncias da classe majoritária até igualar (ou aproximar) a minoritária. | Treino muito mais rápido; reduz uso de memória. | Pode descartar informações valiosas da classe majoritária. |
| **Oversampling** | **Adiciona ou sintetiza** instâncias para a classe minoritária. | Não perde dados reais da classe majoritária. | Aumenta tempo de treino; duplicação simples pode causar *overfitting*. |

---

## 4. Geração de Dados Artificiais: Método SMOTE

O **SMOTE (*Synthetic Minority Over-sampling Technique*)** supera a duplicação ingênua criando **exemplos sintéticos novos** da classe minoritária:
1. Seleciona uma instância $x_i$ da classe minoritária.
2. Encontra seus $k$ **vizinhos mais próximos** pertencentes à mesma classe minoritária.
3. Escolhe aleatoriamente um vizinho $x_{\text{vizinho}}$ e gera um novo ponto sintético por interpolação linear no segmento entre os dois:

$$x_{\text{novo}} = x_i + \lambda \cdot (x_{\text{vizinho}} - x_i), \quad \lambda \sim \mathcal{U}(0, 1)$$

> ⚠️ **Regra de Ouro (Evite Data Leakage!):**  
> **Nunca** aplique Undersampling, Oversampling ou SMOTE antes de separar treino e teste! A reamostragem deve ocorrer **exclusivamente no conjunto de treino** — o conjunto de teste deve preservar a distribuição desbalanceada real de produção.

---

## 5. Laboratório Prático

Execute o script desta aula (carregando a base real `insurance.csv` e comparando o modelo sem balanceamento, `class_weight="balanced"`, Undersampling e SMOTE implementado de forma didática):

```bash
python TOPICOS_AVANCADOS_DE_MACHINE_LEARNING/AULA_07/aula_07_exemplo.py
```

Consulte também o notebook original `Unbal.ipynb`.

> 💡 **Dica prática:** Ao usar validação cruzada em bases desbalanceadas, prefira `StratifiedKFold` e aplique reamostragem dentro de um `Pipeline` por fold.
