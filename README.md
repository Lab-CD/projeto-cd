# 🏀 Quadra em Dados

Relatório interativo dos **Projetos 1, 2 e 3** de Laboratório de Ciência de Dados (UFAPE), desenvolvido em **Python e Flask**. A aplicação integra a análise descritiva univariada e auditoria de qualidade (Projeto 1), a descoberta de padrões via **algoritmos de Clustering** (Projeto 2) e a **Seleção de Variáveis (Feature Selection)** com 8 módulos independentes, Ranking Híbrido e análise de estabilidade (Projeto 3) para o **Grupo 5 (Chicago Bulls e Minnesota Timberwolves)** e para todas as **30 equipes da NBA**. Resultados, gráficos, métodos, fundamentação matemática e interpretação crítica estão no próprio sistema web.

## 🚀 Executar localmente

No **PowerShell**, na raiz do projeto:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Abra **http://127.0.0.1:5000**. Depois da primeira instalação, basta repetir o último comando.

Em Linux ou macOS, use `python3 -m venv .venv` e substitua `.\.venv\Scripts\python.exe` por `.venv/bin/python`.

### 🔄 Desenvolvimento

Para recarregar o servidor quando o código ou o CSV mudar:

```powershell
.\.venv\Scripts\python.exe main.py --dev
```

Templates HTML são recarregados automaticamente. Para ver mudanças no CSS, atualize a página no navegador.

## 🧭 Explorar o relatório

Use os filtros de equipe, variável, método ou medida e clique em **Atualizar análise**. As escolhas ficam registradas na URL.

| Página | Conteúdo |
|---|---|
| `/` | Visão geral das equipes |
| `/dicionario` | Significado, tipo, domínio e unidade das 28 colunas |
| `/preparacao` | Recorte, renomeação e conversão dos dados |
| `/qualidade` | Ausências, inconsistências e detectores de outliers |
| `/descritiva` | Medidas, boxplot, histograma com KDE e jogos extremos |
| `/comparacao` | Gráficos de barras, CV, IQR e assimetria |
| `/projeto-2` | Entrada do **Projeto 2**, com links para as três partes |
| `/clustering` | **Projeto 2 (Parte 1):** K-Means ($K = 2, 3, 4$), 6 perfis de clusters, 7 gráficos obrigatórios, Silhouette Score e teoria |
| `/algoritmos` | **Projeto 2 (Parte 2):** Hierarchical, DBSCAN, GMM, Spectral e K-Means comparados + teoria matemática dos 5 algoritmos |
| `/liga` | **Projeto 2 (Parte 3):** Clustering das 30 equipes por médias na temporada ou dos 2.238 registros time-partida + respostas às 6 questões norteadoras |
| `/projeto-3` | **Projeto 3:** alvo (Y), variáveis candidatas (X) e variáveis removidas por vazamento ou redundância |
| `/selecao-variaveis` | **Projeto 3:** cada técnica (Pearson, Spearman, p-value, VIF, Informação mútua, Random Forest, LASSO, Permutação) com tabela de critérios, ranking e Top 3, 5 e 10 |
| `/ranking-hibrido` | **Projeto 3:** ranking híbrido com as técnicas escolhidas e comparação entre as equipes |
| `/problemas-variaveis` | **Projeto 3:** variáveis problemáticas, VIF, estabilidade bootstrap e os 12 riscos |
| `/relatorio-tecnico` | **Projeto 3:** seleção final, critérios matemáticos e limitações |
| `/relatorio` | Análise completa, interpretação, métodos e conclusões |

A página **Relatório completo** reúne as explicações e a interpretação dos resultados. Os caminhos antigos `/sintese` e `/metodologia` redirecionam para suas seções nessa página.

Os links **Projeto 1** e **Projeto 2** na navegação separam os trabalhos. O Projeto 1 corresponde à análise descritiva até `9e6148c` (`fix(schema)`); suas rotas e cálculos são preservados.

### Projeto 2: decisões metodológicas

- Os cinco modelos usam as sete variáveis padronizadas por `StandardScaler`, ajustado no recorte ativo. PCA é apenas uma projeção visual.
- K-Means, Ward, GMM e Spectral são comparados com K = 2, 3 e 4. K-Means usa `init='k-means++'`, `n_init=10` e `random_state=42`.
- **DBSCAN não recebe K.** Escolha `eps` e `min_samples`; a comparação varia os raios 1,60, 1,85 e 2,20 e inclui o raio informado. A quantidade de grupos é um resultado do algoritmo.
- Silhouette, Davies-Bouldin e Calinski-Harabasz excluem ruído do DBSCAN. Se houver menos de dois grupos reais, são exibidos como indisponíveis. A recomendação geral compara configurações com cobertura integral; resultados com coberturas diferentes precisam ser interpretados separadamente.
- Na visão de equipes, as médias usam partidas completas nas sete variáveis, antes de padronizar entre equipes. Cada equipe tem peso igual. O gráfico temporal mostra médias mensais das equipes de cada grupo, mantendo a classificação da temporada fixa.
- Dados ausentes ou inválidos são excluídos conjuntamente, sem imputação. Zeros e extremos válidos permanecem. A mesma auditoria de qualidade é aplicada ao recorte do grupo e à liga.
- Perfis e conclusões são calculados a partir do modelo ativo. O grupo mais próximo da média é apenas relativamente equilibrado; contagens de faltas, roubos e tocos não bastam para afirmar eficiência defensiva. GMM inclui BIC, AIC e probabilidades de pertencimento.
- Nas Partes 2 e 3, a aba **Comparar algoritmos** reúne tudo o que não depende do algoritmo selecionado: a tabela de decisão, a concordância (ARI) e as classificações de cada observação lado a lado, as médias e os integrantes dos grupos e os seis destaques de desempenho. Quatro métodos usam o K escolhido; o DBSCAN usa os parâmetros de densidade escolhidos. Os cinco gráficos compartilham os mesmos pontos PCA e limites dos eixos.
- Nessa aba, cores e letras são pareadas com o K-Means por interseção máxima de integrantes, com correspondência individual entre grupos. Esse pareamento facilita a leitura, sem pressupor grupos idênticos. O ARI compara as partições independentemente da numeração; exclui o ruído de cada par e informa a cobertura comum. Partições degeneradas ficam sem índice, e concordância não significa qualidade esportiva.

## 📊 Base e método

- **Arquivo:** `data/raw/stats_times_regular_final.csv`, preservado sem alterações.
- **Origem:** 2.238 registros, 28 colunas e 30 equipes.
- **Recorte:** 148 registros, sendo 74 por equipe, de 22/10/2025 a 28/03/2026. São 146 partidas distintas; os dois confrontos diretos aparecem uma vez para cada equipe.
- **Unidade de análise:** uma equipe em uma partida. Jogos contra outros adversários entram nas estatísticas dos dois times, mas os dados desses adversários não entram nas médias nem nas referências comparativas.
- **Convenções:** desvio padrão amostral (`ddof=1`), quartis por interpolação linear, extremos pela regra de 1,5 × IQR e assimetria ajustada de Fisher–Pearson.
- **Tratamento:** zeros e extremos válidos são mantidos. Não há imputação automática. Os mecanismos de ausência são discutidos no relatório, sem execução de testes, pois não há valores ausentes no recorte atual.

A fonte original, a data de coleta e a licença do CSV não foram informadas. O sistema mostra o tamanho e o hash SHA-256 do arquivo para identificar a versão analisada.

## 🧩 Estrutura do projeto

| Caminho | Função |
|---|---|
| `analytics/` | Preparação, qualidade, estatísticas, detectores e gráficos |
| `analytics/clustering.py` | Ajustes, métricas, resumos e comparação dos cinco algoritmos |
| `analytics/clustering_comparison.py` | Comparação dos integrantes, pareamento dos grupos e concordância entre partições |
| `analytics/clustering_service.py` | Recortes e cache dos modelos por aplicação e configuração |
| `app/context.py` | Carregamento dos dados e contexto de filtros compartilhados |
| `app/projects/project1.py` | Apresentação do Projeto 1: análise descritiva e qualidade dos dados |
| `app/projects/project2.py` | Apresentação das três partes do Projeto 2 |
| `app/projects/project3.py` | Apresentação das cinco etapas do Projeto 3 |
| `analytics/feature_selection/` | Um módulo independente por técnica, ranking híbrido, estabilidade e diagnósticos |
| `app/routes.py` | Rotas, validação de filtros e catálogo de projetos (`PROJECTS`) |
| `app/templates/components/` | Componentes de navegação e filtros |
| `app/templates/report/partials/clustering_*.html` | Painel, gráficos, comparação, metodologia, questões e teoria compartilhados |
| `config.py` | Equipes, caminho do CSV e parâmetros da análise |
| `main.py` | Aplicação WSGI e execução local |
| `tests/` | Testes dos dados, cálculos, rotas e inicialização |

Os textos do relatório ficam em `app/templates/report/partials/`. Ao substituir o CSV, confira o esquema em `analytics/schema.py` e atualize os testes que verificam as 74 partidas por equipe.

Para adicionar um projeto, implemente seu contexto em `app/projects/`, seus templates e registre as páginas em `PAGES` e o projeto em `PROJECTS` (`project_entry`: rótulo, código, subtítulo e grupos de páginas) em `app/routes.py`. O seletor de projetos da barra lateral, a navegação e a sequência das páginas seguem esse catálogo; reaproveite as funções analíticas e os componentes existentes conforme o novo contexto.

Os modelos são ajustados sob demanda e reutilizados ao trocar K, variável ou gráfico. O cache é limitado a 64 configurações por aplicação e é recriado ao reiniciar/recarregar os dados; não há resultados persistidos nem alteração do CSV. A primeira abertura de uma comparação calcula todos os modelos daquela população.

## ✅ Testar

Com as dependências instaladas:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
