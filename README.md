# Neural Stints

Previsão de ritmo de corrida e degradação de pneus na Fórmula 1 com redes neurais recorrentes (LSTM/GRU).

> Projeto final da disciplina **Redes Neurais 2**, do Bacharelado em Estatística da Universidade de Brasília (UnB). Em desenvolvimento.

**Demo do painel:** https://schneiderweisse.github.io/Neural_Stints/ (roda no navegador, com a reprodução do GP de São Paulo de 2026 e as previsões feitas ao vivo; ver [demo/README.md](demo/README.md)).

**Primeiro teste ao vivo:** [relatório do GP de São Paulo de 2026](docs/race_reports/2026_sao_paulo.md).

## Motivação

Numa equipe de Fórmula 1, a estratégia de corrida depende de saber como o tempo de volta vai evoluir: quanto o carro ganha com um jogo de pneus novos, quanto perde à medida que o pneu envelhece e quando a degradação passa a custar mais do que uma parada nos boxes. Este projeto tenta responder isso com dados públicos e uma rede neural.

## O que a rede faz

A partir das voltas já disputadas por um piloto numa corrida, a rede prevê:

- **o ritmo das próximas voltas** dentro do stint atual;
- **a curva de desempenho do próximo stint** com um pneu novo de um dado composto: o aquecimento inicial, a degradação e a queda final de rendimento (*cliff*).

Cada previsão vem com um intervalo de incerteza (quantis p10, p50 e p90). Com essas curvas, é possível comparar cenários de estratégia, como "parar agora com o composto X" ou "ficar mais *k* voltas na pista".

## Abordagem

![Como as variáveis entram na rede](docs/figures/variaveis_rede.svg)

- **Arquitetura:** rede recorrente encoder–decoder (LSTM e GRU). O encoder lê a corrida até o momento; o decoder recebe o que já se sabe sobre as voltas futuras (idade do pneu, composto, voltas restantes) e prevê os tempos de volta.
- **Alvo:** ritmo relativo à melhor volta do piloto no treino classificatório, para comparar circuitos e temporadas diferentes.
- **Eras de regulamento:** os dados cobrem as temporadas de 2022 a 2026, que têm regulamentos técnicos e especificações de pneu diferentes. Em vez de um modelo por era, uma única rede é condicionada pelo regulamento, pela especificação do pneu e pela dureza do composto (C1 a C6).
- **Comparação:** os modelos são avaliados contra baselines estatísticos (média móvel, modelo linear misto e gradient boosting), com validação por corrida em ordem cronológica.

## Teste ao vivo

Além da avaliação com dados históricos, a rede é testada durante corridas reais. Um serviço em Python lê o estado da corrida de uma instância local do [f1-dash](https://github.com/slowlydev/f1-dash), que consome o feed oficial de live timing da F1, e gera as previsões a cada volta completada.

## Dados

| Fonte | Uso |
|---|---|
| [TracingInsights](https://github.com/TracingInsights) | Tempos de volta, compostos, idade dos pneus, clima e status de pista (2022–2026) |
| [OpenF1](https://openf1.org) | Voltas, stints e pit stops para checagem cruzada |
| [Jolpica F1](https://github.com/jolpica/jolpica-f1) | Tempos de volta oficiais para checagem cruzada |
| Pirelli / F1.com | Compostos nominados para cada Grande Prêmio |
| Live timing da F1, via f1-dash | Dados ao vivo durante as corridas |

Os dados brutos não ficam neste repositório. Cada fonte tem a sua própria licença ou termos de uso. Como baixar e organizar os dados está em [data/README.md](data/README.md).

## Como rodar

Requer Python 3.11 e git. A partir da pasta do repositório:

```bash
py -3.11 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
py pipeline/fetch_tracinginsights.py
.venv/Scripts/python -m pipeline.build_laps
.venv/Scripts/python -m pipeline.race_laps
.venv/Scripts/python -m pipeline.sequences
.venv/Scripts/python -m modeling.naive      # baseline ingênuo -> runs/naive_<data>/
.venv/Scripts/python -m modeling.lmm        # modelo linear misto -> runs/lmm_<data>/ (~20 s)
.venv/Scripts/python -m modeling.lgbm       # LightGBM com lags, p10/p50/p90 -> runs/lgbm_<data>/ (~4 min)
.venv/Scripts/python -m modeling.gru        # GRU encoder–decoder -> runs/gru_<data>_s1/ (~2 min em CPU)
.venv/Scripts/python -m modeling.gru --cell lstm --hidden 32   # a mesma rede com LSTM -> runs/lstm_<data>_s1/
.venv/Scripts/python -m modeling.backtest   # relatório GRU × ingênuo (corridas do teste) -> runs/gru_.../backtest.html
```

A bateria de treinos (sementes, divisão de 3 × de 5 corridas e busca de hiperparâmetros) usa também a divisão alternativa e leva cerca de 2h40 em CPU; pode ser interrompida e retomada:

```bash
.venv/Scripts/python -m pipeline.sequences --n-test 5 --name dataset_split5
.venv/Scripts/python -m modeling.sweep --deadline 09:00   # -> runs/sweep_<data>/report.md
```

O modelo em uso é a média das 5 sementes da configuração escolhida pela bateria (ensemble, média dos quantis), num run comum que o previsor e o painel tratam como um modelo só:

```bash
.venv/Scripts/python -m modeling.ensemble runs/sweep_20261106/gru_split3_h32_d0.1_lr0.001_s{1,2,3,4,5}   # -> runs/gru_<data>_ens5/
```

A comparação LSTM × GRU treina LSTMs em 4 configurações com 5 sementes (3 treinos em paralelo, ~40 min), escolhe a melhor pela validação e compara o ensemble dela com o da GRU:

```bash
.venv/Scripts/python -m modeling.cells --workers 3   # -> runs/cells_<data>/report.md e runs/lstm_<data>_ens5/
```

O experimento das eras de regulamento treina a GRU escolhida com 5 sementes em cada estratégia: só 2026, só 2022–25, todas as eras sem o embedding de regulamento e fine-tunings em 2026 com três taxas (45 treinos, 3 em paralelo, ~1h15). A escolha é pela validação, e a estratégia em uso vem da bateria `sweep_20261106`:

```bash
.venv/Scripts/python -m modeling.eras --workers 3   # -> runs/eras_<data>/report.md e um ensemble por estratégia
.venv/Scripts/python -m modeling.eras --cell lstm --strategies pooled_noreg   # LSTM sem regulamento -> runs/eras_<data>_lstm/
```

A comparação entre modelos usa as mesmas voltas para todos e dá o intervalo de 95% da diferença de MAE para o último run da lista (bootstrap por piloto:corrida), além da calibração dos quantis; as tabelas estão em [docs/resultados.md](docs/resultados.md#comparação-dos-modelos-na-validação-e-no-teste):

```bash
.venv/Scripts/python -m modeling.compare naive_20261106 lmm_20261120 lgbm_20261120 lstm_20261120_ens5 gru_20261106_ens5   # -> runs/compare_<data>/
```

Durante uma sessão, com o f1-dash rodando (`realtime` em `localhost:4000`), três processos ficam no ar, cada um no seu terminal, gravando em `data/live/<ano>_<circuito>_<sessão>/`:

- o **gravador** salva o fluxo bruto em `recording.jsonl`, no formato do simulador do f1-dash (serve para o replay do projeto e para rever a sessão no próprio painel do f1-dash);
- o **leitor** monta o histórico de voltas em `laps.parquet` (e os dados da sessão em `session.json`);
- o **previsor** roda a LSTM com regulamento (`runs/lstm_20261120_ens5`, ou o modelo de `--run`) a cada volta nova e grava `predictions.parquet` no formato padrão, preenchendo o valor real de cada volta prevista quando ela termina. Se cair e for reaberto, ele retoma o arquivo e prevê as voltas que passaram enquanto estava parado. Só funciona em corridas e sprints, que têm total de voltas.

Enquanto rodam ao vivo, os três pedem ao Windows para não suspender nem apagar a tela (`live/power.py`). Neste notebook, a tela apagar por inatividade já leva ao modo de espera, que corta a rede alguns minutos depois. Mesmo assim, fechar a tampa ou fechar o app onde os terminais rodam interrompe tudo. Se o feed da F1 parar de chegar por mais de 90 s, o leitor avisa no terminal e o painel troca o selo AO VIVO por "SEM DADOS HÁ X MIN".

```bash
.venv/Scripts/python -m live.recorder                     # grava a sessão (SSE do f1-dash)
.venv/Scripts/python -m live.reader                       # ao vivo, lendo o f1-dash a cada 3 s
.venv/Scripts/python -m live.predict                      # previsões na corrida mais recente (modelo: LSTM com regulamento, lstm_20261120_ens5)
.venv/Scripts/python -m live.predict --session 2026_las_vegas_race   # uma corrida específica; espera o live.reader criar a pasta
.venv/Scripts/python -m live.reader --replay <gravação>   # reprodução de uma corrida gravada
.venv/Scripts/python -m live.history 2026_19              # confere: caminho ao vivo × pipeline numa corrida do treino
.venv/Scripts/python -m live.rebuild 2026 "Abu Dhabi Grand Prix"   # corrida que não foi gravada: reconstrói pelo TracingInsights
```

Se a corrida não foi gravada, o `live.rebuild` reconstrói a gravação depois, a partir do TracingInsights: voltas, setores, box, bandeiras, clima e race control. Em seguida, ele roda o leitor e o previsor sobre ela, como numa corrida gravada. O feed reconstruído não tem os minissetores nem as trocas de posição no meio da volta, e o painel marca a corrida como reconstruída. Antes, rode `fetch_tracinginsights`, `fetch_telemetry --event` e `pipeline.race_replay`.

O painel tem oito abas: **Ao Vivo** (a sessão atual pelo f1-dash, ou uma sessão gravada: cronometragem, tempos de volta e, na corrida, as previsões da rede), **Mapa** (o traçado com a posição de cada carro, estimada pelos minissetores, porque o feed não traz as coordenadas), **Replay** (uma corrida já disputada em time-lapse no mapa, acompanhando um piloto: 2 s por volta, e 6 s com zoom quando ele está a menos de 1 s de outro carro; vem da telemetria, com `pipeline.race_replay`. No modo **Duelos previstos pela rede**, cada duelo que a rede previu ao vivo é reproduzido desde a volta da previsão, com o gap previsto e a janela contra o gap real: os que começam, quando o carro de trás chega a menos de 1 s, e os já em curso, quando a rede prevê se ele passa; vem de `modeling.duel_replay`), **Stints** (um stint de um piloto numa corrida ao vivo ou de validação e teste: os tempos de volta reais e a projeção da rede, feita no começo do stint, volta a volta ou a partir de uma volta escolhida, com a degradação real e a projetada), **LSTM** (o modelo ao vivo por dentro: arquitetura com as dimensões reais, pesos por portão e embeddings; o treino e o teste, com os dados e a divisão cronológica, o ciclo de treino, as curvas com a parada antecipada, os hiperparâmetros e a busca que os escolheu; a avaliação do ritmo contra a GRU e o ingênuo e a dos duelos, no backtest e nas corridas ao vivo; a ficha vem de `modeling.model_card` e os duelos, de `modeling.duels_backtest`), **GRU** (o primeiro modelo do mesmo jeito: a célula GRU, o treino e o teste, a avaliação do ritmo e dos duelos e exemplos contra o ingênuo), **Tarefas A e B** (previsto × real para até dois pilotos: o ritmo nas k voltas depois do começo da corrida ou de uma parada, e o stint inteiro de um jogo de pneus, com a degradação real e a prevista) e **Extras** (a LSTM por dentro numa corrida de teste: os embeddings e o caminho deles até o estado inicial, o que entra a cada volta e a célula volta a volta, com os quatro portões, a memória e a saída das 32 unidades, o decoder e a previsão; vem de `modeling.model_trace`, que roda a rede passo a passo com a conta da célula à mão):

```bash
.venv/Scripts/streamlit run dashboard/app.py              # http://localhost:8501
```

O cabeçalho mostra os logos da F1 e da UnB se os arquivos estiverem em `dashboard/assets/` (ver o README da pasta). Por serem marcas registradas, eles ficam fora do git.

A demo pública em `demo/` tem tudo o que o painel tem, menos a parte ao vivo (a leitura do f1-dash e a aba Mapa): a reprodução dos GPs do Catar, de Las Vegas e de São Paulo de 2026 (com as previsões feitas ao vivo), do GP de Abu Dhabi (reconstruído depois, com as previsões refeitas volta a volta) e da corrida de 2019, o Replay de Abu Dhabi, do Catar e de Las Vegas com os duelos previstos pela rede, o treino e a avaliação das duas redes e a LSTM por dentro (Extras). Ela roda no navegador com stlite e é publicada no GitHub Pages. No lugar do logo da F1, o cabeçalho dela tem "F1" em texto. Como montar e atualizar: [demo/README.md](demo/README.md).

Se o leitor for reiniciado no meio da sessão, ele retoma o histórico já gravado. O `live/history.py` transforma esse histórico nas variáveis do treino, usando as mesmas funções do pipeline.

No macOS ou Linux, use `python3` e `.venv/bin/python`.

## Organização

```
pipeline/   scripts de coleta e preparação dos dados
modeling/   modelos (baselines e redes) e cálculo das métricas
live/       leitura do live timing (f1-dash ou gravação), gravador, histórico, previsões ao vivo e reconstrução de uma corrida não gravada
dashboard/  painel Streamlit (abas Ao Vivo, com cronometragem, duelos e previsões; Mapa; Replay; Stints; LSTM; GRU; Tarefas A e B; Extras)
demo/       demo do painel para o GitHub Pages (stlite, sem a parte ao vivo) e os seus dados enxutos
runs/       resultados de cada modelo treinado (fora do git)
data/       dados brutos, intermediários e de referência (ver data/README.md)
docs/       documentos, figuras e relatórios de corrida (race_reports/)
```

O formato dos resultados dos modelos e as métricas calculadas estão em [docs/resultados.md](docs/resultados.md). O que foi feito e decidido a cada dia está no [diário de desenvolvimento](docs/diario.md). Os resultados das corridas ao vivo estão em [docs/race_reports/](docs/race_reports/).

## Aviso

Projeto acadêmico e não oficial, sem qualquer vínculo com a Fórmula 1, a FIA, a Pirelli ou as equipes. Fórmula 1 e marcas relacionadas pertencem aos seus respectivos donos.

## Cronograma

Apresentação em 8 de dezembro de 2026 (terça). Horários de Brasília. O GP de São Paulo recebe a primeira versão da rede ao vivo (v0, modelo simplificado); o GP de Las Vegas, a versão final (v1), que volta a ser testada ao vivo no GP do Catar. O GP de Abu Dhabi não foi gravado ao vivo e foi reconstruído depois da corrida.

✅ concluído · 🔄 em andamento · ⏳ pendente · ➖ não feito · 🔴 teste ao vivo · 🎤 apresentação

*Atualizado em 6 de dezembro de 2026.*

### Semana 1 · 2 a 8 de novembro · v0 em Interlagos

| Data | Atividade | Status |
|---|---|---|
| Seg 2 – Ter 3 | Sparse clone do TracingInsights 2022–2026 (tempos de volta, clima, race control) | ✅ |
| Seg 2 – Ter 3 | Atualização dos dados de 2026 até o GP do México | ✅ |
| Seg 2 – Ter 3 | Tabela de voltas, flags de limpeza, alvo relativo ao quali e sequências encoder/decoder | ✅ |
| Qua 4 | Baseline ingênuo (feito na quinta, 5/11) | ✅ |
| Qua 4 | GRU v0 (feita na quinta, 5/11) | ✅ |
| Qua 4 | Backtest em Austin e México (feito na quinta, 5/11) | ✅ |
| Qui 5 | Serviço ao vivo: leitura do f1-dash | ✅ |
| Qui 5 | Serviço ao vivo: histórico de voltas (retomada, voltas deletadas, variáveis do treino) | ✅ |
| Qui 5 | Serviço ao vivo: gravador das sessões | ✅ |
| Qui 5 | Serviço ao vivo: previsões da GRU sobre o histórico | ✅ |
| Qui 5 | Painel Streamlit: abas Ao Vivo e GRU v0 (antecipado das semanas 2 e 3) | ✅ |
| Sex 6 | Ensaio 1 no TL1 (12h30) e TL2 (16h00): validar a leitura dos dados ao vivo | ✅ |
| Sáb 7 | Ensaio 2 no TL3 (11h30) e quali (15h00), que fornece a referência; congelar a v0 (quali molhado: a referência veio dos treinos livres) | ✅ |
| Dom 8 | 🔴 **GP de São Paulo (14h00):** v0 ao vivo e gravação da corrida ([relatório](docs/race_reports/2026_sao_paulo.md)) | ✅ |

### Semanas 2 e 3 · 9 a 22 de novembro · v1 em Las Vegas

| Data | Atividade | Status |
|---|---|---|
| 9 – 15/11 | Compostos C1–C6 por GP (feito em 10/11); modelo linear misto e LightGBM (feitos em 20/11); LSTM × GRU (feito em 20/11); previsão quantílica (pronta desde a v0; calibração de todos os modelos medida em 20/11); experimento das eras de regulamento (feito em 20/11); avaliação da v0 em Interlagos (feita, com a conferência contra os dados oficiais) | ✅ |
| 16 – 19/11 | Congelar a v1 (feito em 21/11: a LSTM com regulamento); painel com o simulador de estratégia (pendente); ensaio por replay da gravação de Interlagos (feito em 21/11) | 🔄 |
| Qui 19/11 | Ensaio no TL1 de Las Vegas (21h30) | ⏳ |
| Sex 20/11 | Ensaios no TL2 (01h00) e TL3 (21h30) | ⏳ |
| Sáb 21/11 | Quali (01h00), que fornece a referência (TracingInsights, 22 pilotos, puxado em 21/11) | ✅ |
| Dom 22/11 | 🔴 **GP de Las Vegas (01h00, sábado à noite):** v1 ao vivo e gravação da corrida (gravada a partir da volta 12); depois, a aba Replay (corrida pela telemetria e duelos previstos pela rede), também na demo | ✅ |

### Semana 4 · 23 a 29 de novembro · Catar

| Data | Atividade | Status |
|---|---|---|
| 23 – 26/11 | Avaliação ao vivo (Interlagos × Las Vegas); backtest do simulador de estratégia contra as paradas reais (passaram para a semana 5) | ⏳ |
| Sex 27/11 | Abas LSTM (arquitetura, portões, embeddings, treino e avaliação) e Stints (ritmo real × projeção da rede), no painel e na demo | ✅ |
| 27 – 29/11 | Ablação com telemetria (se houver tempo); figuras finais; redação do relatório | 🔄 |
| Sáb 28/11 | Quali do Catar (15h00) gravado ao vivo (`data/live/2026_lusail_qualifying`): a referência da corrida, porque o TracingInsights ainda não o tinha publicado | ✅ |
| Dom 29/11 | 🔴 **GP do Catar (13h00, 57 voltas):** corrida inteira gravada ao vivo (`data/live/2026_lusail_race`), com a LSTM prevendo da volta 2 à 56 (MAE de 0,613 s, cobertura de 74%); no mesmo dia, o Replay pela telemetria e os Stints, também na demo | ✅ |

### Semana 5 · 30 de novembro a 6 de dezembro · Abu Dhabi

Horários do GP de Abu Dhabi convertidos de Yas Marina (UTC+4) para Brasília (UTC−3); confira no [calendário oficial](https://www.formula1.com/en/racing/2026) perto da data.

| Data | Atividade | Status |
|---|---|---|
| Ter 1 – Qui 3/12 | Avaliação ao vivo: Interlagos (GRU v0) × Las Vegas e Catar (LSTM), com os relatórios de corrida de Las Vegas e do Catar | ⏳ |
| Ter 1 – Qui 3/12 | Redação do relatório e figuras finais; backtest do simulador de estratégia contra as paradas reais (se houver tempo) | ⏳ |
| Qui 3/12 | Preparação para Abu Dhabi: dados de 2026 até o Catar (TracingInsights) e ensaio do stack ao vivo. O circuito (Yas Marina, conhecido da LSTM) e os compostos C3, C4 e C5 já estão nas tabelas de referência | ⏳ |
| Sex 4/12 | Ensaios no TL1 (06h30) e no TL2 (10h00): f1-dash, gravador e leitor (não gravados) | ➖ |
| Sáb 5/12 | TL3 (07h30) e quali (11h00), não gravados; a referência da corrida veio do quali publicado pelo TracingInsights | ➖ |
| Dom 6/12 | 🔴 **GP de Abu Dhabi (10h00, 58 voltas):** a corrida não foi gravada ao vivo. À tarde, ela foi reconstruída pelo TracingInsights (`live/rebuild.py`, em `data/live/2026_yas_marina_circuit_race`), com a LSTM prevendo cada volta só com as anteriores, como ao vivo (MAE de 0,610 s, cobertura de 76%); o Replay, os duelos previstos e os Stints, também na demo | ✅ |
| Dom 6/12 | Abas das redes para a apresentação: GRU e LSTM com o treino e o teste (dados, divisão, ciclo de treino, hiperparâmetros) e a avaliação do ritmo e dos duelos (backtest dos duelos agora também da LSTM); a aba **Extras**, com os embeddings, a entrada da rede e a célula LSTM volta a volta, portão a portão. No painel e na demo | ✅ |
| Dom 6/12 | Correção do traçado no Replay e no Mapa: as pistas saíam espelhadas, porque o desenho não invertia o y das coordenadas da F1 para o SVG. Yas Marina aparecia no sentido horário, e Catar e Las Vegas também estavam invertidas | ✅ |

### Semana 6 · 7 e 8 de dezembro · apresentação

| Data | Atividade | Status |
|---|---|---|
| Seg 7/12 | Avaliação de Abu Dhabi e os números finais das três corridas ao vivo e de Abu Dhabi (reconstruída) no relatório e na demo; ensaio da apresentação | ⏳ |
| Ter 8/12 | 🎤 **Apresentação** do trabalho, com demonstração pelo painel: as corridas gravadas, o Replay com os duelos previstos, os Stints e a LSTM por dentro | ⏳ |
