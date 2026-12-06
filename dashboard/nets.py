"""O que as abas GRU e LSTM mostram do mesmo jeito: a arquitetura, os dados e a divisão, o ciclo de treino,
os hiperparâmetros e a avaliação dos duelos.

Tudo sai de arquivos pequenos, porque o painel não roda PyTorch (a demo roda no navegador):
- runs/<run>/model_card.json (modeling/model_card.py): camadas, portões, embeddings e o tamanho das divisões;
- runs/duels_<data>/metrics.json (modeling/duels_backtest.py): duelos na validação e no teste, das duas redes;
- data/processed/replay/<corrida>_duels.json (modeling/duel_replay.py): duelos das corridas ao vivo.
"""
import json
from collections import Counter

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import data
from modeling.figures import THEMES, base_layout

C = THEMES["dark"]
REPLAY = data.ROOT / "data" / "processed" / "replay"
SPLIT_PT = {"train": "treino", "val": "validação", "test": "teste"}
FEATURE_PT = {
    "pace_in": "ritmo da volta", "s1_pace": "ritmo no setor 1", "s2_pace": "ritmo no setor 2", "s3_pace": "ritmo no setor 3",
    "speed_i1_rel": "velocidade no ponto 1", "speed_i2_rel": "velocidade no ponto 2", "speed_fl_rel": "velocidade na linha",
    "speed_st_rel": "velocidade no speed trap", "gap_ahead": "gap para o da frente", "gap_leader": "gap para o líder",
    "position": "posição", "track_temp": "temperatura da pista", "air_temp": "temperatura do ar", "humidity": "umidade",
    "clean_live": "volta limpa", "neutralised": "SC/VSC", "yellow": "bandeira amarela", "traffic": "tráfego",
    "rain": "chuva", "race_progress": "progresso da corrida", "laps_remaining": "voltas restantes",
    "tyre_life": "idade do pneu", "stint_lap": "volta no stint", "stint": "número do stint", "fresh_tyre": "pneu novo",
    "pit_in": "entrada no box", "pit_out": "saída do box", "is_soft": "pneu macio", "is_medium": "pneu médio",
    "is_hard": "pneu duro", "laps_total": "voltas da corrida", "ref_from_quali": "referência do quali",
}
CAT_PT = {"circuit": "circuito", "driver": "piloto", "team_year": "equipe-ano", "regulation": "regulamento"}
HYPER = [  # (chave, nome, para que serve)
    ("hidden", "Estado", "unidades de cada camada recorrente: a memória da corrida"),
    ("context", "Contexto estático", "resumo de circuito, piloto, equipe e regulamento"),
    ("dropout", "Dropout", "zera ao acaso partes do estado inicial e da saída do decoder no treino"),
    ("cat_dropout", "Dropout das categorias", "troca ao acaso a categoria por <unk>, para a rede saber lidar com pilotos e circuitos novos"),
    ("lr", "Taxa de aprendizado (Adam)", "tamanho do passo do otimizador"),
    ("weight_decay", "Decaimento dos pesos", "puxa os pesos para zero (regularização L2)"),
    ("batch", "Lote", "sequências piloto-corrida por passo do otimizador"),
    ("max_epochs", "Máximo de épocas", "limite do treino"),
    ("patience", "Paciência (parada antecipada)", "épocas sem melhora na validação antes de parar"),
    ("clip", "Corte do gradiente", "norma máxima do gradiente, contra explosões na retropropagação no tempo"),
]
CELL_GATES = {"lstm": "4 portões", "gru": "3 portões"}
thousands = lambda v: f"{v:,}".replace(",", ".")
pct = lambda v: f"{v:.0%}"
dec = lambda v, k=2: f"{v:.{k}f}".replace(".", ",")


def card(run_id: str) -> dict | None:
    path = data.RUNS / run_id / "model_card.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def chart(fig) -> None:
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


# ------------------------------------------------------------------ arquitetura
def architecture_svg(k: dict) -> str:
    """O encoder–decoder com as dimensões do modelo."""
    f, h, ctx = k["features"], k["hidden"], k["context"]
    cell = k["cell"].upper()
    gates = CELL_GATES.get(k["cell"], "")
    emb = " · ".join(f"{CAT_PT.get(c, c)} ({e['dims']})" for c, e in zip(f["static_cat"], k["embeddings"].values()))
    box = lambda x, y, w, hh, title, lines, color: (
        f"<rect x='{x}' y='{y}' width='{w}' height='{hh}' rx='8' fill='#161b22' stroke='{color}' stroke-width='1.6'/>"
        f"<text x='{x + 12}' y='{y + 22}' fill='#e6edf3' font-size='14' font-weight='600'>{title}</text>" +
        "".join(f"<text x='{x + 12}' y='{y + 42 + 17 * i}' fill='#9aa4af' font-size='12'>{t}</text>" for i, t in enumerate(lines)))
    arrow = lambda x1, y1, x2, y2: (f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='#7d8590' stroke-width='1.6' "
                                   f"marker-end='url(#arr)'/>")
    g = C[k["cell"]] if k["cell"] in C else C["lstm"]
    state = ["memória (c) e", f"saída (h), {h} cada"] if k["cell"] == "lstm" else ["um vetor só (h),", f"{h} números"]
    parts = ["<svg viewBox='0 0 1180 390' width='100%' role='img' aria-label='arquitetura da rede' "
             "style='font-family:system-ui,-apple-system,Segoe UI,sans-serif'>",
             "<defs><marker id='arr' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto'>"
             "<path d='M0,0 L10,5 L0,10 z' fill='#7d8590'/></marker></defs>",
             box(10, 30, 250, 118, "Voltas 1 … t (o passado)", [f"{len(f['observed'])} observadas: ritmo, setores,",
                 "velocidades, gaps, clima, bandeiras", f"{len(f['known'])} conhecidas: pneu, idade, stint,", "paradas, progresso"], "#30363d"),
             box(300, 30, 230, 118, f"Encoder {cell}", [f"{h} unidades · {gates}", "lê a corrida volta a volta",
                 f"entrada: {len(f['observed']) + len(f['known']) + ctx} por volta"], g),
             box(570, 46, 150, 86, "Estado na volta t", state, g),
             box(760, 30, 230, 118, f"Decoder {cell}", [f"{h} unidades · {gates}", f"{k['horizon']} passos: voltas t+1 … t+{k['horizon']}",
                 f"entrada: {len(f['known']) + ctx} por volta"], g),
             box(1020, 30, 150, 118, "Saída", ["dropout 0,1", f"linear {h} → 3", "p10 ≤ p50 ≤ p90", "do ritmo relativo"], "#3987e5"),
             box(760, 196, 230, 86, "Voltas t+1 … t+10", [f"só as {len(f['known'])} conhecidas: pneu,", "paradas, progresso (nunca o ritmo)"], "#30363d"),
             box(10, 250, 520, 118, "Contexto estático", [f"embeddings: {emb}", f"+ {len(f['static_x'])} numéricas: voltas da corrida, referência do quali",
                 f"→ linear {ctx} + tanh: inicializa o estado do encoder", "e entra em cada volta do encoder e do decoder"], "#d29922"),
             arrow(260, 89, 296, 89), arrow(530, 89, 566, 89), arrow(720, 89, 756, 89), arrow(990, 89, 1016, 89),
             arrow(875, 196, 875, 152),
             arrow(330, 250, 360, 152), arrow(530, 300, 800, 152),
             "<text x='1095' y='175' fill='#9aa4af' font-size='12' text-anchor='middle'>× referência</text>",
             "<text x='1095' y='192' fill='#9aa4af' font-size='12' text-anchor='middle'>= tempo de volta</text>",
             "</svg>"]
    return "".join(parts)


def layers_table(k: dict) -> None:
    layers = pd.DataFrame(k["layers"]).rename(columns={"camada": "Camada", "tipo": "Tipo", "entrada": "Entrada",
                                                       "saida": "Saída", "parametros": "Parâmetros"})
    st.dataframe(layers, hide_index=True, width="stretch", column_config={"Parâmetros": st.column_config.NumberColumn(format="%d")})
    enc = next(l["parametros"] for l in k["layers"] if l["camada"].startswith("Encoder"))
    st.caption(f"Total por rede: {thousands(k['params_member'])} parâmetros; o ensemble tem {k['members']} redes, "
               f"{thousands(k['params_total'])} no total. Cada camada recorrente tem um bloco de pesos de entrada (W), um "
               f"recorrente (U) e os vieses por portão ({CELL_GATES.get(k['cell'], '')}): por isso o encoder sozinho tem "
               f"{thousands(enc)} parâmetros.")


# ------------------------------------------------------------------ dados e treino
def split_figure(k: dict, color: str) -> go.Figure:
    """As corridas de cada divisão no calendário (ano × etapa)."""
    fig = go.Figure()
    styles = {"train": (C["muted"], "treino"), "val": ("#d29922", "validação"), "test": (color, "teste")}
    for split, (col, name) in styles.items():
        races = k["data"][split]["races"]
        x = [int(r.split("_")[1]) for r, _ in races]
        y = [int(r.split("_")[0]) for r, _ in races]
        fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name=f"{name} ({len(races)})", text=[lab for _, lab in races],
                                 marker=dict(size=13, color=col, symbol="square", line=dict(color=C["surface"], width=1)),
                                 hovertemplate=f"%{{text}} · etapa %{{x}} · {name}<extra></extra>"))
    fig.update_xaxes(title_text="etapa do campeonato", dtick=2)
    fig.update_yaxes(autorange="reversed", dtick=1, tickformat="d")
    fig = base_layout(fig, 260, "dark", top=40)
    fig.update_layout(hovermode="closest")
    return fig


def split_table(k: dict) -> pd.DataFrame:
    rows = []
    for split in ("train", "val", "test"):
        s = k["data"][split]
        years = Counter(r.split("_")[0] for r, _ in s["races"])
        rows.append({"divisão": SPLIT_PT[split], "corridas": len(s["races"]),
                     "quais": ", ".join(f"{y}: {n}" for y, n in sorted(years.items())) if split == "train"
                     else ", ".join(lab.split(" ", 1)[1] for _, lab in s["races"]),
                     "sequências piloto-corrida": s["sequences"], "voltas": s["laps"], "voltas limpas (alvo)": s["clean_laps"],
                     "origens de previsão": s["windows"]})
    return pd.DataFrame(rows)


def train_loop_svg(k: dict, hp: dict, color: str, seeds: int) -> str:
    """O ciclo de treino, do embaralhamento à parada antecipada e ao ensemble."""
    n_seq, n_val = k["data"]["train"]["sequences"], len(k["data"]["val"]["races"])
    batches = int(np.ceil(n_seq / hp["batch"]))
    cell = k["cell"].upper()

    def box(x, y, w, title, lines, stroke="#30363d"):
        return (f"<rect x='{x}' y='{y}' width='{w}' height='92' rx='8' fill='#161b22' stroke='{stroke}' stroke-width='1.6'/>"
                f"<text x='{x + 12}' y='{y + 21}' fill='#e6edf3' font-size='13.5' font-weight='600'>{title}</text>" +
                "".join(f"<text x='{x + 12}' y='{y + 41 + 16 * i}' fill='#9aa4af' font-size='12'>{t}</text>"
                        for i, t in enumerate(lines)))
    arrow = lambda d, label="", lx=0, ly=0: (
        f"<path d='{d}' fill='none' stroke='#7d8590' stroke-width='1.6' marker-end='url(#arr2)'/>" +
        (f"<text x='{lx}' y='{ly}' fill='#9aa4af' font-size='12' text-anchor='middle'>{label}</text>" if label else ""))
    lr = str(hp["lr"]).replace(".", ",")
    parts = [
        "<svg viewBox='0 0 1180 330' width='100%' role='img' aria-label='ciclo de treino' "
        "style='font-family:system-ui,-apple-system,Segoe UI,sans-serif'>",
        "<defs><marker id='arr2' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto'>"
        "<path d='M0,0 L10,5 L0,10 z' fill='#7d8590'/></marker></defs>",
        box(10, 50, 205, "1. Embaralha", [f"as {thousands(n_seq)} sequências", "piloto-corrida do treino", "(uma corrida de um piloto)"]),
        box(240, 50, 205, f"2. Lote de {hp['batch']}", [f"{hp['batch']} corridas com padding", "no fim (o encoder é causal,", "o padding não vaza)"]),
        box(470, 50, 230, "3. Forward", [f"encoder {cell} lê cada corrida", "uma vez; de cada volta t, o", f"decoder prevê t+1 … t+{k['horizon']}"], color),
        box(725, 50, 205, "4. Perda pinball", ["média nos quantis 0,1/0,5/0,9,", "só nas voltas limpas e nas", f"origens t ≥ {k['min_context']}"]),
        box(955, 50, 215, "5. Backward e passo", ["retropropagação no tempo,", f"corte da norma em {dec(hp['clip'], 1)}, Adam",
                                                  f"(lr {lr}, decaimento {hp['weight_decay']:g})"]),
        box(955, 222, 215, "6. Validação", [f"perda pinball nas {n_val} corridas", "de validação, sem dropout", "e sem atualizar pesos"], "#d29922"),
        box(625, 222, 305, "7. Parada antecipada", ["melhorou: guarda os pesos da época;",
                                                    f"{hp['patience']} épocas seguidas sem melhorar:", "para e volta aos pesos da melhor"]),
        box(10, 222, 430, f"8. Ensemble de {seeds} sementes", ["repete 1–7 com outras sementes (pesos iniciais,",
                                                               "ordem dos lotes, dropout); a previsão final é", "a média dos quantis das redes"], color),
        arrow("M215,96 L236,96"), arrow("M445,96 L466,96"), arrow("M700,96 L721,96"), arrow("M930,96 L951,96"),
        arrow("M1062,50 C1062,8 342,8 342,46", f"próximo lote ({batches} por época)", 700, 22),
        arrow("M1062,142 L1062,218", "fim da época", 1012, 186),
        arrow("M955,268 L934,268"),
        arrow("M780,222 L780,180 L112,180 L112,146", "senão, nova época", 450, 174),
        arrow("M625,268 L444,268", "parou", 535, 260),
        "</svg>"]
    return "".join(parts)


def process_section(run_id: str, k: dict | None, cfg: dict, model: str) -> None:
    """Como a rede foi treinada e testada: dados, divisão, ciclo de treino e teste."""
    hp, ens = cfg["hyperparameters"], cfg.get("ensemble") or {}
    color = C.get(model, C["lstm"])
    if k is None or "data" not in k:
        st.info(f"Falta a ficha do modelo com o resumo dos dados: rode `python -m modeling.model_card runs/{run_id}`.")
        return
    d = k["data"]
    st.markdown("**Os dados e a divisão**")
    st.markdown(
        f"Cada exemplo é uma **sequência piloto-corrida**: as voltas de um piloto numa corrida, em ordem. As corridas "
        f"de 2022 a 2026 (as molhadas ficam de fora: a rede só prevê pneu liso) são divididas **por corrida e em ordem "
        f"cronológica**: o treino vai até o meio de 2026, a validação são as {len(d['val']['races'])} corridas seguintes e "
        f"o teste, as {len(d['test']['races'])} últimas antes do fim do dataset. Assim a rede nunca vê, no treino, voltas "
        "de uma corrida que vai prever, nem do futuro dela.")
    chart(split_figure(k, color))
    st.dataframe(split_table(k), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%d") for c in
                                ("corridas", "sequências piloto-corrida", "voltas", "voltas limpas (alvo)", "origens de previsão")})
    st.caption("Voltas limpas: com tempo, fora da volta 1, sem entrar ou sair dos boxes, sem SC/VSC/bandeira vermelha, em "
               "pneu liso e até 107% da mediana do piloto na corrida. Só elas entram na perda e na avaliação, mas todas "
               "entram na entrada do encoder. Origem de previsão: o fim de uma volta t, de "
               f"onde a rede prevê as {k['horizon']} voltas seguintes. O alvo é o ritmo relativo, tempo de volta / melhor "
               "volta do piloto no quali − 1, padronizado com a média e o desvio do treino.")
    st.markdown("**O ciclo de treino**")
    st.markdown(train_loop_svg(k, hp, color, len(ens.get("members", [1]))), unsafe_allow_html=True)
    st.markdown(
        "**O teste.** Os pesos finais são os da melhor época na validação; o teste entra uma vez só, no fim, para medir. "
        "A validação também escolheu os hiperparâmetros (o tamanho do estado e o dropout, na bateria abaixo) e a largura "
        "da janela dos duelos, então o teste é a única medida que não participou de nenhuma escolha. As métricas: "
        "**MAE** da mediana (p50) em segundos, **cobertura** do intervalo p10–p90 (o ideal é 80%), a **perda pinball** e a "
        "melhora sobre o **ingênuo**, que repete a média das 3 últimas voltas limpas do piloto. Depois, o teste de verdade: "
        "as corridas ao vivo, com a rede rodando volta a volta sobre o feed da F1.")


def hyper_table(hp: dict) -> None:
    rows = [{"hiperparâmetro": name, "valor": str(hp[key]).replace(".", ","), "para que serve": why}
            for key, name, why in HYPER if key in hp]
    rows.append({"hiperparâmetro": "Perda", "valor": "pinball nos quantis 0,1, 0,5 e 0,9",
                 "para que serve": "ensina a mediana e a faixa de 80% ao mesmo tempo; só nas voltas limpas"})
    rows.append({"hiperparâmetro": "Embeddings", "valor": ", ".join(f"{CAT_PT.get(c, c)} {d}" for c, d in hp["emb_dims"].items()),
                 "para que serve": "dimensões dos vetores das categorias"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def early_stop_table(hist: pd.DataFrame, patience: int) -> None:
    stop = hist.groupby("seed").agg(épocas=("epoch", "max"), melhor=("val_loss", "idxmin"))
    stop["melhor época"] = hist.loc[stop["melhor"], "epoch"].to_numpy()
    stop["perda na validação"] = hist.loc[stop["melhor"], "val_loss"].to_numpy()
    stop["MAE h=1 (s)"] = hist.loc[stop["melhor"], "val_mae_h1"].to_numpy()
    stop["segundos por época"] = hist.groupby("seed")["seconds"].mean().to_numpy()
    stop = stop.drop(columns="melhor").reset_index().rename(columns={"seed": "semente", "épocas": "épocas rodadas"})
    st.dataframe(stop, hide_index=True, width="stretch",
                 column_config={"perda na validação": st.column_config.NumberColumn(format="%.4f"),
                                "MAE h=1 (s)": st.column_config.NumberColumn(format="%.3f"),
                                "segundos por época": st.column_config.NumberColumn(format="%.1f")})
    st.caption(f"Parada antecipada: cada semente treina até {patience} épocas seguidas sem melhorar a perda na validação e "
               f"volta aos pesos da melhor época; por isso roda a melhor época + {patience}. A perda de treino segue caindo "
               "depois da melhor época, enquanto a de validação para ou sobe: o começo do sobreajuste, que a parada corta.")


# ------------------------------------------------------------------ duelos
def duel_metrics() -> dict | None:
    """O backtest mais recente com as duas redes (runs/duels_<data>/metrics.json com a chave models)."""
    for name in data.runs("duels"):
        m = json.loads((data.RUNS / name / "metrics.json").read_text(encoding="utf-8"))
        if "models" in m:
            return m | {"_dir": name}
    return None


def live_duels(run_id: str) -> list[dict]:
    """Resumo dos duelos das corridas ao vivo previstas por este run (modeling/duel_replay.py)."""
    out = []
    for p in sorted(REPLAY.glob("*_duels.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("run") == run_id:
            out.append(r)
    return sorted(out, key=lambda r: r.get("first_origin") or 0)


def reliability_figure(res: dict, color: str) -> go.Figure:
    fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=C["muted"], dash="dot", width=1),
                               name="calibração perfeita", hoverinfo="skip"))
    for split, dash, name in (("val", "dash", "validação"), ("test", "solid", "teste")):
        cal = res[split]["calibracao"]
        x = [v["previsto"] for v in cal.values()]
        y = [v["real"] for v in cal.values()]
        n = [int(v["n"]) for v in cal.values()]
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=name, customdata=n,
                                 line=dict(color=color, dash=dash, width=2), marker=dict(size=[6 + v ** 0.5 / 1.5 for v in n]),
                                 hovertemplate=f"{name}: previsto %{{x:.0%}} · aconteceu %{{y:.0%}} · %{{customdata}} situações<extra></extra>"))
    fig.update_xaxes(title_text="chance prevista de disputa nas 10 voltas", tickformat=".0%", range=[0, 1])
    fig.update_yaxes(title_text="frequência real", tickformat=".0%", range=[0, 1])
    fig = base_layout(fig, 340, "dark", top=40)
    fig.update_layout(hovermode="closest")
    return fig


def duel_table(res: dict) -> pd.DataFrame:
    labels = {"val": "validação", "test": "teste", "sao_paulo_ao_vivo": "São Paulo, ao vivo"}
    rows = []
    for key, lab in labels.items():
        if key not in res:
            continue
        m = res[key]
        rows.append({"onde": lab, "situações": m["situacoes"], "disputas reais": m["disputas_reais"],
                     "precisão rede": m["precisao_rede"], "precisão ingênuo": m["precisao_ingenuo"],
                     "recall rede": m["recall_rede"], "recall ingênuo": m["recall_ingenuo"],
                     "erro da volta, rede": m["erro_volta_rede"], "erro da volta, ingênuo": m["erro_volta_ingenuo"],
                     "janela de 80% cobriu": m["cobertura_janela_80"],
                     "Brier rede": m["brier_rede"], "Brier taxa constante": m["brier_taxa_constante"]})
    return pd.DataFrame(rows)


def live_duel_table(lives: list[dict]) -> pd.DataFrame:
    rows = []
    for r in lives:
        s, o, b = r["summary_origins"], r["summary_ongoing_origins"], r["brier_ongoing"]
        rows.append({"corrida": f"{r['year']} {r['event'].replace(' Grand Prix', '')}",
                     "previsões": "refeitas (reconstruída)" if r["live_origins"] == 0 else
                     ("ao vivo" if r["live_origins"] == r["origins"] else "ao vivo + refeitas"),
                     "disputas previstas (com desfecho)": s["n"] - s["interrompidos"], "aconteceram": s["precisao"],
                     "começaram na janela": s["na_janela"], "duelos em curso: acerto (passa ou segura)": o["acerto"],
                     "Brier da ultrapassagem": b["rede"], "Brier taxa base": b["taxa_base"]})
    return pd.DataFrame(rows)


def duels_section(model: str, run_id: str) -> None:
    color = C.get(model, C["lstm"])
    name = model.upper()
    st.markdown(
        f"A {name} prevê o ritmo de cada piloto; o duelo sai de juntar as previsões de dois carros. Para o carro de trás "
        "(B), a 1–5 s do da frente (A) ao fim da volta t, o gap projetado depois de k voltas é a soma das diferenças de "
        "tempo previstas, e a incerteza vem da largura dos quantis:")
    st.latex(r"\text{gap}_k = \text{gap}_0 + \sum_{h \le k}\big(\hat t^{\,50}_{B,h} - \hat t^{\,50}_{A,h}\big), \qquad "
             r"\sigma_k = s\,\sqrt{\Big(\sum_{h\le k}\tfrac{p90_{B,h}-p10_{B,h}}{2{,}563}\Big)^2 + "
             r"\Big(\sum_{h\le k}\tfrac{p90_{A,h}-p10_{A,h}}{2{,}563}\Big)^2}")
    st.markdown("Com o gap normal, P(gap ≤ 1 s) dá a chance de B chegar à zona de ataque até a volta k. A disputa é "
                "prevista quando essa chance passa de 50% nas 10 voltas; a volta provável é onde ela cruza 50%, e a janela "
                "de 80% vai de 10% a 90%. O fator s = 0,5 foi escolhido na validação para a janela cobrir 80% das disputas. "
                "O desfecho real sai dos tempos de volta; a conta para na primeira parada, SC/VSC ou pneu de chuva, porque "
                "a projeção supõe pista livre.")
    m = duel_metrics()
    if m is None or model not in m["models"]:
        st.info("Ainda não há o backtest dos duelos desta rede: rode `python -m modeling.duels_backtest`.")
        return
    res = m["models"][model]
    t = res["test"]
    cols = st.columns(5)
    from dashboard.model_tab import tile
    tile(cols[0], "Precisão (teste)", pct(t["precisao_rede"]), f"ingênuo {pct(t['precisao_ingenuo'])}")
    tile(cols[1], "Recall (teste)", pct(t["recall_rede"]), f"ingênuo {pct(t['recall_ingenuo'])}")
    tile(cols[2], "Volta da disputa", f"±{dec(t['erro_volta_rede'])} volta",
         f"{pct(t['dentro_1_volta_rede'])} a ±1 volta · ingênuo ±{dec(t['erro_volta_ingenuo'])}")
    tile(cols[3], "Janela de 80%", pct(t["cobertura_janela_80"]), "das disputas reais começaram nela")
    tile(cols[4], "Brier (teste)", dec(t["brier_rede"], 3), f"taxa constante {dec(t['brier_taxa_constante'], 3)}")
    st.caption("Precisão: das disputas previstas, quantas aconteceram. Recall: das que aconteceram, quantas foram previstas. "
               "Brier: erro quadrático médio da chance prevista (0 é perfeito); a taxa constante prevê sempre a frequência "
               "média de disputas, então ficar abaixo dela quer dizer que a chance traz informação.")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Por divisão**")
        st.dataframe(duel_table(res), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="percent") for c in
                                    ("precisão rede", "precisão ingênuo", "recall rede", "recall ingênuo", "janela de 80% cobriu")} |
                     {c: st.column_config.NumberColumn(format="%.2f") for c in ("erro da volta, rede", "erro da volta, ingênuo")} |
                     {c: st.column_config.NumberColumn(format="%.3f") for c in ("Brier rede", "Brier taxa constante")})
        other = next((o for o in m["models"] if o != model), None)
        if other:
            ot = m["models"][other]["test"]
            st.caption(f"Mesmas situações para as duas redes. No teste, a {other.upper()} teve precisão {pct(ot['precisao_rede'])}, "
                       f"recall {pct(ot['recall_rede'])}, erro da volta ±{dec(ot['erro_volta_rede'])} e Brier "
                       f"{dec(ot['brier_rede'], 3)}. O ingênuo projeta o gap com a média das 3 últimas voltas limpas de cada "
                       "um e não tem chance, só a volta.")
    with c2:
        st.markdown("**Calibração da chance de disputa**")
        chart(reliability_figure(res, color))
    lives = live_duels(run_id)
    if lives:
        st.markdown("**Nas corridas ao vivo**")
        st.dataframe(live_duel_table(lives), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="percent") for c in
                                    ("aconteceram", "começaram na janela", "duelos em curso: acerto (passa ou segura)")} |
                     {c: st.column_config.NumberColumn(format="%.3f") for c in ("Brier da ultrapassagem", "Brier taxa base")})
        st.caption("Contado sobre os tempos oficiais (TracingInsights), por previsão (cada volta). Duelos em curso: com o "
                   "carro de trás já a menos de 1 s, a mesma projeção dá a chance de o gap passar de zero, a ultrapassagem. "
                   "A rede prevê cada piloto sem saber do outro (ar sujo, DRS), e essa chance não foi calibrada: só em Abu "
                   "Dhabi ela bateu a taxa base. Detalhes duelo a duelo na aba Replay.")
