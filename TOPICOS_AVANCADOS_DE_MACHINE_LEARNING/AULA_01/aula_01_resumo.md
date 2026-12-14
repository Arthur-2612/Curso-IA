# Aula 01 — Engenharia de Atributos, PCA e Seleção de Atributos

> 🧩 Módulo: **Tópicos Avançados de Machine Learning**  
> 📍 Foco: Pré-processamento, Tratamento de Valores Faltantes e Outliers, Binning, Decomposição de Datas, Redução de Dimensionalidade (PCA), Maldição da Dimensionalidade e Seleção de Características (ANOVA, Qui-Quadrado).

A **Engenharia de Atributos (*Feature Engineering*)** é o processo de criar, transformar, extrair e selecionar características (*features*) que representem melhor o problema de negócio modelado. Em projetos reais de Ciência de Dados, a qualidade das características costuma impactar mais o desempenho do modelo do que a escolha isolada do algoritmo.

---

## 1. As 5 Etapas da Engenharia de Atributos (`1.1.Engenharia e Seleção de Atributos.pdf`)

1. **Pré-processamento:** Tratamento de valores faltantes (*missing values*) e valores extremos (*outliers*).
2. **Codificação de Categorias:** Transformação de variáveis nominais/ordinais em números (*One-Hot Encoding*, *Label Encoding*).
3. **Dimensionamento de Características:** Padronização (*StandardScaler*) e Normalização (*MinMaxScaler*).
4. **Geração e Extração de Características:** *Binning*, decomposição de datas e projeções como **PCA**.
5. **Seleção de Características Importantes:** Filtragem das variáveis que maximizam a capacidade de generalização do modelo.

### 1.1 Tratamento de Valores Faltantes
A maioria dos classificadores não tolera valores nulos (`NaN`). Antes de imputar dados, deve-se investigar se existe uma causa natural de negócio para a ausência. As estratégias clássicas são:
- **Exclusão de instâncias:** Quando a proporção de registros incompletos é pequena e aleatória.
- **Imputação em atributos numéricos:** Preferencialmente pela **Mediana** (mais robusta contra outliers do que a média).
- **Imputação em atributos categóricos:** Pela **Moda** (categoria mais frequente) ou criação de uma categoria explícita `"Outros"` / `"Desconhecido"`.

### 1.2 Tratamento de Outliers
Não existe uma regra universal, mas duas abordagens são amplamente usadas:
- **Regra de negócio:** Ex.: idades negativas, teto salarial conhecido.
- **Regra estatística dos 3 desvios padrão:** Valores fora do intervalo $[\mu - 3\sigma, \mu + 3\sigma]$ são investigados como anomalias.
- **Ações possíveis:** Remover o registro anômalo ou aplicar normalização/substituição pela mediana ou limites (*winsorization*).

### 1.3 Geração de Características: Binning e Decomposição de Datas
- **Binning (Agrupamento em faixas ou categorias):** Reduz a complexidade e melhora a generalização. Em atributos categóricos com baixa cardinalidade/frequência (ex.: `Eletrodomésticos`, `educação`, `qualificação` no dataset de crédito), agrupa-se categorias raras em **`outros`**. Em atributos numéricos, converte valores contínuos em faixas (ex.: faixas etárias).
- **Decomposição de Datas:** Para o modelo, uma data bruta (`"01/01/2019"`) é apenas texto sem padrão. Ao extrair **Ano**, **Mês**, **Dia da Semana** e **Feriado**, o algoritmo consegue capturar sazonalidade e comportamento cíclico.

---

## 2. Redução de Dimensionalidade com PCA (`1.6.PCA.pdf`)

A **Análise de Componentes Principais (PCA — *Principal Component Analysis*)** resolve o problema da **alta dimensionalidade**, que reduz a capacidade de generalização dos modelos.

$$\mathbf{Z} = \mathbf{X}_{\text{padronizado}} \cdot \mathbf{W}_k$$

Onde $\mathbf{W}_k$ contém os $k$ autovetores associados aos maiores autovalores da matriz de covariância de $\mathbf{X}$.

### Características Fundamentais do PCA
- **Atributos sintéticos:** Cria novas variáveis ortogonais (*Componentes Principais*: `PC1`, `PC2`, ...) que são projeções lineares das variáveis originais (ex.: reduzir 11 atributos de um carro — potência, cilindradas, peso, emissões, etc. — para 4 componentes `AtribA..AtribD`).
- **Preservação de variância:** Cada componente captura a máxima variância possível não explicada pelos componentes anteriores.
- **Perda de interpretabilidade funcional:** Os novos atributos não representam mais diretamente conceitos do negócio, impossibilitando avaliar a importância individual das variáveis originais.
- **Regra de ouro no pipeline:** O PCA deve ser ajustado (`fit`) **apenas nos dados de treino** e aplicado (`transform`) com os mesmos parâmetros nos dados de teste e em produção.

---

## 3. Seleção de Características Importantes (`1.8.Seleção de Atributos.pdf`)

Diferente do PCA (que cria variáveis sintéticas), a **Seleção de Atributos (*Feature Selection*)** escolhe um subconjunto das características originais ("naturais" e criadas) que tornam o modelo mais genérico.

### 3.1 Maldição da Dimensionalidade
A inclusão excessiva de atributos irrelevantes ou redundantes **deteriora a performance do modelo**, aumentando a esparsidade dos dados e levando ao **superajuste (*overfitting*)**.

### 3.2 Princípios e Técnicas
- **Atributos generalistas vs. específicos:** Priorizar atributos que capturam o padrão geral em vez de memorizar casos particulares.
- **Atributos não correlacionados:** Remover variáveis altamente colineares que carregam informação duplicada.
- **Técnicas principais:**
  - **Força Bruta / Wrapper (ex.: RFE):** Testa subconjuntos de atributos diretamente no modelo (alto custo computacional).
  - **Testes Estatísticos / Filter:**
    - **ANOVA (Teste F):** Mede a relação entre atributos **numéricos** e um alvo **categórico**.
    - **Qui-Quadrado ($\chi^2$):** Mede a independência entre atributos **categóricos** (ou não negativos) e o alvo categórico.

---

## 4. Laboratório Prático

Execute o exemplo completo em Python desta aula (usando a base real `credit_simple.csv` e dados sintéticos/sklearn):

```bash
python TOPICOS_AVANCADOS_DE_MACHINE_LEARNING/AULA_01/aula_01_exemplo.py
```

Consulte também os notebooks originais da aula: `EngAtributos.ipynb`, `PCA.ipynb` e `SelecaoAtributos.ipynb`.

> 💡 **Dica prática:** Sempre aplique `fit_transform` no conjunto de treino e apenas `transform` no conjunto de teste para evitar *data leakage*.
