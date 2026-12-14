# Aula 04 — Custo e Classificação Sensível ao Custo

> 🧩 Módulo: **Tópicos Avançados de Machine Learning**  
> 📍 Foco: Custos Assimétricos de Erro, Falso Positivo vs. Falso Negativo no Negócio, Matriz de Custo Financeiro, Escolha de Modelos Orientada a Custo e Estratégias para Melhoria de Modelos.

Na maioria das competições acadêmicas, o "melhor modelo" é aquele com maior acurácia global. No mundo corporativo, porém, **nem todo erro custa o mesmo preço**. Um modelo com acurácia ligeiramente menor pode gerar **muito menos prejuízo financeiro** (ou salvar mais vidas) do que um modelo com acurácia maior.

---

## 1. Cenário de Prevenção de Fraude / Crédito (`4.1.Custo.pdf`)

Em uma base de 1.000 clientes de empréstimo, comparamos dois classificadores:
- **Modelo A:** Acerto global de **70%** → **250 Falsos Positivos** (25%) e **50 Falsos Negativos** (5%).
- **Modelo B:** Acerto global de **69%** → **230 Falsos Positivos** (23%) e **80 Falsos Negativos** (8%).

### 1.1 O Significado Financeiro de Cada Erro
- **Falso Positivo (Perda de Dinheiro):** Conceder empréstimo a um mau pagador → **Prejuízo médio de R\$ 1.000,00**.
- **Falso Negativo (Perda de Oportunidade):** Negar empréstimo a um bom pagador → **Perda média de R\$ 450,00**.

### 1.2 Cálculo do Custo Total (Matriz de Custo)

$$\text{Custo Total} = (FP \times C_{FP}) + (FN \times C_{FN})$$

| Tipo de Perda | Modelo A (70% acerto) | Modelo B (69% acerto) |
| :--- | :---: | :---: |
| **Perda de Dinheiro (FP × R\$ 1.000)** | R\$ 250.000,00 | R\$ 230.000,00 |
| **Perda de Oportunidade (FN × R\$ 450)** | R\$ 22.500,00 | R\$ 36.000,00 |
| **Perda Total** | **R\$ 272.500,00** | **R\$ 266.000,00** ✅ |

> 💡 **Lição fundamental:** Mesmo tendo 1% a menos de acurácia, o **Modelo B economiza R\$ 6.500,00** a cada 1.000 solicitações porque comete menos erros do tipo mais caro (Falsos Positivos)!

---

## 2. Custo em Outros Domínios Críticos

A assimetria entre FP e FN depende totalmente do domínio:
- **Diagnóstico Médico (ex.: câncer ou doença grave):** Um **Falso Negativo** (dizer que o paciente doente está saudável) pode ser fatal, enquanto um Falso Positivo apenas leva a exames complementares.
- **Previsão do Tempo / Alertas Climáticos:** Ignorar uma tempestade severa (Falso Negativo) causa danos materiais e riscos à população muito maiores do que emitir um alerta preventivo em um dia que acaba nublado.

---

## 3. Como "Melhorar" um Modelo?

Conforme resumido no encerramento dos slides, a melhoria contínua de um modelo apoia-se em quatro pilares:
1. **Testando diferentes algoritmos:** Comparar famílias distintas (lineares, probabilísticos, árvores, ensembles, redes neurais).
2. **Parametrizando algoritmos (Tuning):** Ajustar hiperparâmetros e o **limiar de decisão (*threshold*)** para minimizar a função de custo do negócio.
3. **Selecionando e tratando dados:** Limpeza, remoção de ruídos, tratamento de outliers e balanceamento.
4. **Seleção de atributos:** Manter as variáveis mais informativas e remover ruído/redundância.

---

## 4. Laboratório Prático

Execute o exemplo completo em Python desta aula (reproduzindo a matriz de custo dos slides e otimizando o limiar de probabilidade de um classificador real para minimizar o prejuízo financeiro):

```bash
python TOPICOS_AVANCADOS_DE_MACHINE_LEARNING/AULA_04/aula_04_exemplo.py
```

> 💡 **Dica prática:** Em produção, reavalie periodicamente o limiar (*threshold*) sempre que os custos financeiros de FP ou FN mudarem.
