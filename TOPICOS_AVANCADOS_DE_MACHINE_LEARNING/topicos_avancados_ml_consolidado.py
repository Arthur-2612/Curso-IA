"""
================================================================================
SCRIPT MASTER CONSOLIDADO: TÓPICOS AVANÇADOS DE MACHINE LEARNING
================================================================================
Este script unifica e demonstra, de forma prática, fluida e comentada,
todos os 8 tópicos avançados estudados ao longo do módulo:

1. AULA 01: Engenharia de Atributos, PCA e Seleção Estatística (ANOVA)
2. AULA 02: Variabilidade de Modelos (Intervalos de Confiança)
3. AULA 03: Comparação Estatística de Modelos (Teste Z Bicaudal)
4. AULA 04: Matriz de Custo Financeiro (Falsos Positivos vs. Falsos Negativos)
5. AULA 05: Técnicas Avançadas de Clusters (Hopkins, Silhueta e Índice de Dunn)
6. AULA 06: Classificação Multilabel (Binary Relevance, Exact Match e Hamming Loss)
7. AULA 07: Datasets Desbalanceados (Baseline vs. class_weight='balanced')
8. AULA 08: AutoML e Tuning de Hiperparâmetros (GridSearchCV vs. RandomizedSearchCV)

Execute este arquivo para uma visão panorâmica completa do módulo!
================================================================================
"""

import math
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris, load_wine, make_classification, make_multilabel_classification
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, recall_score, silhouette_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def cabecalho(modulo: str, descricao: str) -> None:
    print("\n" + "#" * 80)
    print(f" {modulo.upper()} — {descricao}")
    print("#" * 80)


# ==============================================================================
# TÓPICO 01: ENGENHARIA DE ATRIBUTOS, PCA E SELEÇÃO (ANOVA)
# ==============================================================================
cabecalho("Aula 01", "PCA e Seleção de Atributos (ANOVA)")
wine = load_wine()
X_std = StandardScaler().fit_transform(wine.data)
pca = PCA(n_components=4, random_state=42).fit(X_std)
sel = SelectKBest(f_classif, k=3).fit(wine.data, wine.target)
top3 = [wine.feature_names[i] for i in sel.get_support(indices=True)]
print(f"• PCA (13 -> 4 componentes): {pca.explained_variance_ratio_.sum() * 100:.2f}% da variância preservada.")
print(f"• Top 3 atributos via ANOVA: {top3}")


# ==============================================================================
# TÓPICO 02: VARIABILIDADE DE MODELOS (INTERVALOS DE CONFIANÇA)
# ==============================================================================
cabecalho("Aula 02", "Intervalos de Confiança (Média e Proporção)")
margem_media = 1.96 * (12.61 / math.sqrt(100))
margem_prop = 1.96 * math.sqrt((0.90 * 0.10) / 1000)
print(f"• IC 95% Média (n=100, X=88.2%, s=12.61%): [{88.2 - margem_media:.2f}%, {88.2 + margem_media:.2f}%]")
print(f"• IC 95% Proporção (n=1000, p=90%):        [{(0.90 - margem_prop)*100:.2f}%, {(0.90 + margem_prop)*100:.2f}%]")


# ==============================================================================
# TÓPICO 03: TESTE DE HIPÓTESE COMPARANDO DOIS MODELOS
# ==============================================================================
cabecalho("Aula 03", "Teste Z Bicaudal (Naive Bayes vs. Multilayer Perceptron)")
se = math.sqrt((2.61 ** 2) / 40 + (2.31 ** 2) / 40)
z_stat = (79.2 - 79.8) / se
p_val = 2.0 * float(norm.cdf(-abs(z_stat)))
print(f"• Estatística Z = {z_stat:.4f} | Valor-p bicaudal = {p_val:.4f} (alfa = 0.05)")
print("• Conclusão: Não rejeita H0 — sem diferença estatística significante; prefira o modelo mais rápido!")


# ==============================================================================
# TÓPICO 04: MATRIZ DE CUSTO ASSIMÉTRICO
# ==============================================================================
cabecalho("Aula 04", "Classificação Sensível ao Custo (Empréstimos)")
perda_a = 250 * 1000 + 50 * 450
perda_b = 230 * 1000 + 80 * 450
print(f"• Modelo A (70% acerto): Perda Total = R$ {perda_a:,.2f}")
print(f"• Modelo B (69% acerto): Perda Total = R$ {perda_b:,.2f} (Economia de R$ {perda_a - perda_b:,.2f}!)")


# ==============================================================================
# TÓPICO 05: TÉCNICAS AVANÇADAS DE CLUSTERS (HOPKINS + SILHUETA + DUNN)
# ==============================================================================
cabecalho("Aula 05", "Validação de Clusters (Hopkins, Silhueta e Dunn)")
X_iris = StandardScaler().fit_transform(load_iris().data)
rng = np.random.default_rng(42)
m = int(0.15 * len(X_iris))
amostra_real = X_iris[rng.choice(len(X_iris), m, replace=False)]
amostra_rand = rng.uniform(X_iris.min(0), X_iris.max(0), size=(m, X_iris.shape[1]))
nn = NearestNeighbors(n_neighbors=2).fit(X_iris)
u_sum = float(np.sum(nn.kneighbors(amostra_rand, 1)[0][:, 0]))
w_sum = float(np.sum(nn.kneighbors(amostra_real, 2)[0][:, 1]))
hopkins = u_sum / (u_sum + w_sum)

km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X_iris)
sil = silhouette_score(X_iris, km.labels_)
grupos = [X_iris[km.labels_ == c] for c in range(3)]
max_diam = max(float(np.max(cdist(g, g))) for g in grupos)
min_inter = min(float(np.min(cdist(grupos[i], grupos[j]))) for i in range(3) for j in range(i + 1, 3))
print(f"• Estatística de Hopkins (Iris): {hopkins:.4f} (forte estrutura de clusters)")
print(f"• K-Means (K=3): Silhueta = {sil:.4f} | Índice de Dunn = {min_inter / max_diam:.4f}")


# ==============================================================================
# TÓPICO 06: CLASSIFICAÇÃO MULTILABEL & MÉTRICAS
# ==============================================================================
cabecalho("Aula 06", "Classificação Multilabel (Binary Relevance)")
X_ml, Y_ml = make_multilabel_classification(n_samples=300, n_features=12, n_classes=4, random_state=42)
X_tr, X_te, Y_tr, Y_te = train_test_split(X_ml, Y_ml, test_size=0.3, random_state=42)
br = MultiOutputClassifier(RandomForestClassifier(n_estimators=40, random_state=42)).fit(X_tr, Y_tr)
Y_pred = br.predict(X_te)
print(f"• Exact Match (Subset Accuracy): {accuracy_score(Y_te, Y_pred):.2%}")
print(f"• Hamming Loss (menor=melhor):   {hamming_loss(Y_te, Y_pred):.4f}")


# ==============================================================================
# TÓPICO 07: DATASETS DESBALANCEADOS
# ==============================================================================
cabecalho("Aula 07", "Datasets Desbalanceados (Baseline vs. class_weight='balanced')")
X_ub, y_ub = make_classification(n_samples=800, n_features=10, weights=[0.93, 0.07], random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X_ub, y_ub, test_size=0.3, stratify=y_ub, random_state=42)
m_base = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_tr, y_tr)
m_bal = RandomForestClassifier(n_estimators=50, class_weight="balanced", random_state=42).fit(X_tr, y_tr)
print(f"• Baseline:                Recall(1) = {recall_score(y_te, m_base.predict(X_te)):.2%} | F1(1) = {f1_score(y_te, m_base.predict(X_te)):.4f}")
print(f"• class_weight='balanced': Recall(1) = {recall_score(y_te, m_bal.predict(X_te)):.2%} | F1(1) = {f1_score(y_te, m_bal.predict(X_te)):.4f}")


# ==============================================================================
# TÓPICO 08: AUTOML E TUNING DE HIPERPARÂMETROS
# ==============================================================================
cabecalho("Aula 08", "Tuning de Modelos (Grid Search vs. Random Search)")
X_tr, X_te, y_tr, y_te = train_test_split(wine.data, wine.target, test_size=0.3, stratify=wine.target, random_state=42)
grade = {"n_estimators": [30, 60], "max_depth": [3, 6, None]}
gs = GridSearchCV(RandomForestClassifier(random_state=42), grade, cv=3).fit(X_tr, y_tr)
rs = RandomizedSearchCV(RandomForestClassifier(random_state=42), grade, n_iter=4, cv=3, random_state=42).fit(X_tr, y_tr)
print(f"• GridSearchCV:       Acurácia Teste = {accuracy_score(y_te, gs.predict(X_te)):.2%} | Params = {gs.best_params_}")
print(f"• RandomizedSearchCV: Acurácia Teste = {accuracy_score(y_te, rs.predict(X_te)):.2%} | Params = {rs.best_params_}")
print("\n✅ Execução consolidada do Módulo 04 concluída com sucesso!")
