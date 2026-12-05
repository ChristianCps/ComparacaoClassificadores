# Comparação entre classificadores lineares, baseados em distância, árvores de decisão e SVM

Detecção de sites de phishing com a base **Phishing Websites** (UCI Machine Learning Repository, dataset 327). Projeto desenvolvido na **UNIVEM – Centro Universitário Eurípides de Marília**.

**Autores:** Alan Rodrigues de Melo Stati · Christian Dantas de Alencar Campos · Cristhian Leandro Goes Garcia · João Pedro Nery Evangelista da Silva · Rafael Moreno Mendonça


## Objetivo

Comparar quatro famílias de classificadores na tarefa de separar páginas legítimas de páginas de phishing:

- Regressão Logística (linear);
- K-Nearest Neighbors – KNN (baseado em distância);
- Árvore de Decisão;
- Support Vector Machine – SVM.

A comparação considera desempenho preditivo, incerteza estatística, capacidade de generalização, custo computacional e explicabilidade.

## Tecnologias utilizadas

| Tecnologia | Uso |
|:--|:--|
| Python 3.12.3 | Linguagem dos experimentos |
| scikit-learn 1.9.1 | Modelos, pipelines, GridSearchCV, validadores e métricas |
| pandas 3.0.6 / NumPy 2.5.4 | Leitura e manipulação dos dados |
| SciPy 1.18.1 | Testes estatísticos (Friedman, Wilcoxon, binomial/McNemar, t) |
| Matplotlib | Figuras |
| Git / GitHub | Versionamento e publicação |

## Dataset

- Arquivo original: `data/Training Dataset.csv`
- Registros originais: 11.055; atributos preditores: 30 (codificados em −1, 0 e 1)
- Variável-alvo: `Result` (`-1` = phishing; `1` = legítimo)
- Valores ausentes: 0
- **Duplicatas exatas removidas antes de qualquer divisão: 5.206 (47,1%)**
- Registros únicos: 5.849 (3.019 phishing e 2.830 legítimos)

**Atenção metodológica:** 64 vetores de atributos aparecem associados às duas classes (128 linhas). Eles foram preservados, mas todas as linhas com o mesmo vetor de atributos pertencem ao mesmo grupo de validação (`StratifiedGroupKFold`), de modo que nunca ficam separadas entre treino e teste. Esses conflitos impõem um teto de acurácia de cerca de 98,9%.

## Metodologia

1. Leitura, inspeção e remoção das duplicatas exatas.
2. Agrupamento das observações com vetor de atributos idêntico.
3. **Teste independente:** primeira partição de um `StratifiedGroupKFold` de 5 folds (semente 42): 4.679 observações de treino e 1.170 de teste. Hiperparâmetros escolhidos por `GridSearchCV` (5 folds agrupados) apenas no treino; IC de 95% por bootstrap (2.000 reamostragens) e McNemar exato com correção de Holm.
4. **Validação cruzada aninhada repetida:** laço externo 5 × 5 repetições (25 estimativas por modelo) e laço interno de 3 folds. Teste de Friedman e teste t reamostrado corrigido (Nadeau e Bengio) com Holm.
5. **Sensibilidade a duplicatas:** três protocolos de validação com os mesmos hiperparâmetros (com duplicatas, sem duplicatas aleatório, sem duplicatas agrupado).
6. **Curva de aprendizado** e medição de tempos (busca, treino e predição).
7. **Explicabilidade:** coeficientes da Regressão Logística, importância da Árvore e importância por permutação para os quatro modelos.

`StandardScaler` está dentro de um `Pipeline` para Regressão Logística, KNN e SVM (ajustado apenas no treino de cada fold); a Árvore não é padronizada. A métrica de seleção é o F1 da classe phishing.

### Grades de hiperparâmetros

- Regressão Logística: `C = [0.001, 0.01, 0.1, 1, 10, 100]`
- KNN: `n_neighbors = [1, 3, 5, 7, 9, 11, 15, 21, 31]`; `metric = [euclidean, manhattan]`; `weights = [uniform, distance]`
- Árvore: `max_depth = [3, 5, 7, 10, 15, 20, None]`; `criterion = [gini, entropy]`; `min_samples_leaf = [1, 2, 5]`
- SVM: linear com `C = [0.01, 0.1, 1, 10]`; RBF com `C = [0.1, 1, 10, 100]` e `gamma = [scale, 0.003, 0.01, 0.1, 0.3]`

Nenhum hiperparâmetro numérico selecionado no teste independente ficou na borda da grade.

## Resultados

### Conjunto de teste independente (1.170 observações)

| Modelo | Acurácia | Precisão (phishing) | Recall (phishing) | F1 (phishing) | ROC-AUC | F1, IC 95% |
|:--|--:|--:|--:|--:|--:|:--|
| Regressão Logística | 0,926 | 0,943 | 0,911 | 0,927 | 0,977 | [0,910; 0,941] |
| KNN | 0,944 | 0,944 | 0,947 | 0,945 | 0,978 | [0,932; 0,958] |
| Árvore de Decisão | 0,931 | 0,925 | 0,942 | 0,934 | 0,949 | [0,918; 0,947] |
| SVM | 0,950 | 0,946 | 0,957 | 0,951 | 0,988 | [0,938; 0,963] |

### Validação cruzada aninhada (média ± desvio-padrão em 25 folds externos)

| Modelo | Acurácia | Recall | F1 | ROC-AUC |
|:--|--:|--:|--:|--:|
| Regressão Logística | 0,921 ± 0,007 | 0,915 ± 0,012 | 0,923 ± 0,007 | 0,976 ± 0,003 |
| KNN | 0,944 ± 0,005 | 0,944 ± 0,008 | 0,945 ± 0,005 | 0,988 ± 0,003 |
| Árvore de Decisão | 0,932 ± 0,008 | 0,941 ± 0,014 | 0,935 ± 0,008 | 0,964 ± 0,015 |
| SVM | 0,950 ± 0,005 | 0,947 ± 0,008 | 0,951 ± 0,005 | 0,985 ± 0,005 |

### Custo computacional (uma CPU; predição = conjunto de teste completo)

| Modelo | Parâmetros selecionados | Busca (s) | Treino final (s) | Predição (ms) | Por amostra (µs) |
|:--|:--|--:|--:|--:|--:|
| Regressão Logística | `C = 0,1` | 0,9 | 0,009 | 0,29 | 0,2 |
| KNN | `k = 3, manhattan, pesos distance` | 7,6 | 0,004 | 68,65 | 58,7 |
| Árvore de Decisão | `entropy, profundidade 15, folha mín. 1` | 2,0 | 0,006 | 0,16 | 0,1 |
| SVM | `rbf, C = 10, gamma = scale` | 39,1 | 0,174 | 54,57 | 46,6 |

### Comparação estatística

| Comparação (A − B) | Δ F1 médio (CV aninhada) | p, t corrigido (Holm) | p, McNemar no teste (Holm) |
|:--|--:|--:|--:|
| SVM − Regressão Logística | +0,029 | < 0,001 | 0,007 |
| SVM − Árvore de Decisão | +0,017 | < 0,001 | 0,058 |
| SVM − KNN | +0,006 | 0,027 | 0,698 |
| KNN − Regressão Logística | +0,023 | < 0,001 | 0,118 |
| KNN − Árvore de Decisão | +0,011 | 0,021 | 0,344 |
| Árvore de Decisão − Regressão Logística | +0,012 | 0,021 | 0,698 |

O teste de Friedman indicou diferença global entre os modelos (χ² = 66,9; p < 0,001).

### Efeito das duplicatas (acurácia na validação cruzada de 5 folds)

| Modelo | A: com duplicatas | B: sem duplicatas, aleatória | C: sem duplicatas, agrupada | A − C (p.p.) |
|:--|--:|--:|--:|--:|
| Regressão Logística | 0,928 | 0,919 | 0,920 | 0,7 |
| KNN | 0,963 | 0,935 | 0,942 | 2,1 |
| Árvore de Decisão | 0,959 | 0,933 | 0,938 | 2,0 |
| SVM | 0,962 | 0,952 | 0,950 | 1,2 |

### Principais conclusões

- O **SVM com kernel RBF** teve o melhor desempenho no teste e na validação aninhada, seguido por KNN, Árvore de Decisão e Regressão Logística.
- No teste, as diferenças entre SVM, KNN e Árvore são pequenas diante dos intervalos de confiança; o McNemar com Holm só confirma SVM > Regressão Logística. Na validação aninhada, as diferenças são consistentes, mas de magnitude pequena (até 1,7 p.p. de F1 entre SVM e Árvore).
- A Regressão Logística tem o menor recall e quase nenhuma diferença entre treino e teste (alto viés); KNN e Árvore sobreajustam mais o treino.
- Árvore e Regressão Logística predizem o teste em menos de 1 ms; KNN e SVM levam dezenas de milissegundos.
- Manter as duplicatas infla a acurácia estimada de KNN e Árvore em cerca de 2 pontos percentuais.
- `URL_of_Anchor` e `SSLfinal_State` são os atributos mais importantes nos quatro modelos.

## Limitações

- Uma única base, histórica, com atributos já engenheirados; alguns dependem de serviços externos.
- Ruído de rótulo (64 vetores conflitantes, preservados).
- Conjunto de teste com 1.170 observações (intervalos de confiança largos); folds repetidos não são independentes.
- Limiar de decisão não ajustado; grades finitas; tempos medidos em uma única máquina.
- Coeficientes e importâncias indicam associação, não causalidade.

## Estrutura

```text
comparacao-classificadores/
├── data/
│   └── Training Dataset.csv
├── src/
│   ├── config.py
│   ├── carregar_dados.py
│   ├── pre_processamento.py
│   ├── modelos.py
│   ├── avaliacao.py
│   ├── estatistica.py
│   └── graficos.py
├── resultados/
│   ├── metricas_modelos.csv
│   ├── cv_aninhada_scores.csv / cv_aninhada_resumo.csv
│   ├── testes_estatisticos.csv / testes_mcnemar.csv
│   ├── sensibilidade_duplicatas.csv
│   ├── hiperparametros_cv_aninhada.csv
│   ├── curva_aprendizado.csv
│   ├── coeficientes_logistica.csv / importancia_arvore.csv / importancia_permutacao.csv
│   ├── predicoes_teste.csv / resumo_dados.json / resumo_experimento.json
│   └── *.png (comparação, ROC, matrizes de confusão, boxplot, curva de aprendizado, importâncias)
├── main.py
├── README.md
└── requirements.txt
```

## Como executar

Testado com Python 3.12 (as dependências em `requirements.txt` aceitam versões anteriores, mas só a 3.12 foi testada).

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
python main.py --data "data/Training Dataset.csv"
```

O script executa todas as etapas (`holdout`, `explicacao`, `extras`, `aninhada`, `final`) e grava tabelas e figuras em `resultados/`. Em uma CPU leva cerca de 15 minutos; use `--jobs -1` para paralelizar. Opções úteis:

```bash
python main.py --etapa aninhada --tempo-max 240   # roda uma etapa; a validação aninhada é retomável
python main.py --rapido --saida /tmp/teste        # execução curta para conferir o ambiente
```

Os resultados intermediários ficam em `resultados/_cache`; apague essa pasta para recalcular tudo do zero. Para regenerar o PDF do artigo: `pip install reportlab` e `python artigo/gerar_artigo.py`.

## Reprodutibilidade

As sementes são fixas (`42`, `123`, `1000+repetição`, `0`). Métricas devem ser reproduzíveis com as mesmas versões de bibliotecas; os **tempos** variam conforme o hardware. Os resultados deste README correspondem aos arquivos em `resultados/` (ambiente: Linux-6.18.44-fc-v1098-x86_64-with-glibc2.39).

## Referências

COVER, Thomas; HART, Peter. Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, v. 13, n. 1, p. 21–27, 1967.

CORTES, Corinna; VAPNIK, Vladimir. Support-vector networks. *Machine Learning*, v. 20, n. 3, p. 273–297, 1995.

BREIMAN, Leo et al. **Classification and regression trees**. Belmont: Wadsworth, 1984.

DEMŠAR, Janez. Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research*, v. 7, p. 1–30, 2006.

HASTIE, Trevor; TIBSHIRANI, Robert; FRIEDMAN, Jerome. **The elements of statistical learning**. 2. ed. New York: Springer, 2009.

MOHAMMAD, Rami M.; MCCLUSKEY, Lee. **Phishing Websites**. UCI Machine Learning Repository, 2012. DOI: https://doi.org/10.24432/C51W2X.

NADEAU, Claude; BENGIO, Yoshua. Inference for the generalization error. *Machine Learning*, v. 52, n. 3, p. 239–281, 2003.

PEDREGOSA, Fabian et al. Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, v. 12, p. 2825–2830, 2011.
