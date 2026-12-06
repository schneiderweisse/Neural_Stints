"""Aba Extras: a LSTM por dentro, com uma corrida de teste.

- Embeddings: como a rede representa circuito, piloto, equipe-ano e regulamento (one-hot × matriz de
  embedding, vizinhos pela similaridade de cosseno, o mapa em 2D) e o caminho dos embeddings até o estado
  inicial da LSTM (contexto, h₀ e c₀).
- Da volta ao tensor: o que entra a cada volta (valor bruto e padronizado) e a sequência inteira que o
  encoder lê.
- Dentro da célula: o player (dashboard/lstm_cell_player.html) com os portões, a memória e a saída volta a
  volta, o decoder desenrolado e a previsão.
- A corrida pelos portões: os portões e a memória das 32 unidades ao longo da corrida.

Os números vêm de runs/<run>/trace.json (modeling/model_trace.py), que roda a semente 1 do ensemble passo a
passo, e dos embeddings da ficha do modelo (modeling/model_card.py). O painel não roda PyTorch.
"""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from dashboard import data
from dashboard.lstm_tab import embedding_scatter
from dashboard.nets import CAT_PT, FEATURE_PT, card, chart
from modeling.figures import THEMES, base_layout, fmt_lap

C = THEMES["dark"]
PLAYER = Path(__file__).resolve().parent / "lstm_cell_player.html"
KIND = {"pace_in": "pct", "s1_pace": "pct", "s2_pace": "pct", "s3_pace": "pct", "speed_i1_rel": "pct",
        "speed_i2_rel": "pct", "speed_fl_rel": "pct", "speed_st_rel": "pct", "gap_ahead": "s", "gap_leader": "s",
        "position": "pos", "track_temp": "temp", "air_temp": "temp", "humidity": "hum", "race_progress": "prog"}
BOOL = {"clean_live", "neutralised", "yellow", "traffic", "rain", "fresh_tyre", "pit_in", "pit_out", "is_soft", "is_medium",
        "is_hard", "ref_from_quali"}
QUANT = {"f": ("portão de esquecimento f", "gate"), "i": ("portão de entrada i", "gate"), "g": ("candidato g", "signed"),
         "o": ("portão de saída o", "gate"), "c": ("memória c", "signed"), "h": ("saída h", "signed")}
COMPOUND_PT = {"SOFT": "macio", "MEDIUM": "médio", "HARD": "duro", "INTERMEDIATE": "intermediário", "WET": "chuva"}


def kind(name: str) -> str:
    return "bool" if name in BOOL else KIND.get(name, "int")


def raw_text(name: str, v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    k = kind(name)
    if k == "pct":
        return f"{v * 100:+.1f}%".replace(".", ",")
    if k == "s":
        return f"{v:.2f} s".replace(".", ",")
    if k == "pos":
        return f"P{int(round(v))}"
    if k == "temp":
        return f"{v:.1f} °C".replace(".", ",")
    if k == "hum":
        return f"{v:.0f}%"
    if k == "bool":
        return "sim" if v >= 0.5 else "não"
    if k == "prog":
        return f"{v:.0%}"
    return str(int(round(v)))


@st.cache_resource(max_entries=2, show_spinner=False)
def trace(run_id: str) -> dict | None:
    d = data.RUNS / run_id
    if (d / "trace.json").exists():
        return json.loads((d / "trace.json").read_text(encoding="utf-8"))
    if (d / "trace.json.gz").exists():
        return json.loads(gzip.decompress((d / "trace.json.gz").read_bytes()).decode("utf-8"))
    return None


# ------------------------------------------------------------------ cores e faixas em SVG
def div_color(v: float, lim: float) -> str:
    t = max(-1.0, min(1.0, v / lim))
    a, b = (np.array([28, 33, 40]), np.array([57, 135, 229]) if t < 0 else np.array([227, 160, 58]))
    c = (a + (b - a) * abs(t)).round().astype(int)
    return "#" + "".join(f"{x:02x}" for x in c)


def cells(x: float, y: float, vals, lim: float, size: int = 16, per_row: int | None = None, label: str = "",
          names=None) -> str:
    per_row = per_row or len(vals)
    out = []
    for j, v in enumerate(vals):
        cx, cy = x + (j % per_row) * (size + 2), y + (j // per_row) * (size + 2)
        tip = f"{names[j] if names else f'{label} {j + 1}'}: {v:.3f}".replace(".", ",")
        out.append(f"<rect x='{cx}' y='{cy}' width='{size}' height='{size}' rx='2' fill='{div_color(v, lim)}'>"
                   f"<title>{tip}</title></rect>")
    return "".join(out)


def text(x, y, s, size=12, color="#9aa4af", weight=400, anchor="start") -> str:
    return (f"<text x='{x}' y='{y}' fill='{color}' font-size='{size}' font-weight='{weight}' "
            f"text-anchor='{anchor}'>{s}</text>")


def arrow(x1, y1, x2, y2) -> str:
    return (f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='#7d8590' stroke-width='1.6' "
            "marker-end='url(#ax)'/>")


SVG_HEAD = ("<svg viewBox='0 0 1180 {h}' width='100%' role='img' aria-label='{label}' "
            "style='font-family:system-ui,-apple-system,Segoe UI,sans-serif'>"
            "<defs><marker id='ax' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto'>"
            "<path d='M0,0 L10,5 L0,10 z' fill='#7d8590'/></marker></defs>")


def onehot_svg(e: dict, cat: str, item: str) -> str:
    """One-hot (V posições) × matriz de embedding (V × d) = a coluna da categoria, um vetor de d números."""
    names, vec = e["names"], np.array(e["vectors"])
    V, dm = vec.shape
    j = names.index(item)
    size = max(8, min(16, int(880 / V)))
    lim = float(np.abs(vec).max())
    parts = [SVG_HEAD.format(h=150 + dm * (size + 2), label="one-hot e embedding")]
    parts.append(text(10, 18, f"One-hot: {V} posições, um único 1 (na posição {j} = {item})", 13, "#e6edf3", 600))
    for k in range(V):
        parts.append(f"<rect x='{10 + k * (size + 2)}' y='28' width='{size}' height='{size}' rx='2' "
                     f"fill='{'#7ee8c2' if k == j else '#161b22'}' stroke='#30363d'><title>{names[k]}</title></rect>")
    y0 = 78
    parts.append(text(10, y0 - 8, f"Matriz de embedding E ({V} × {dm}), aprendida no treino: uma coluna por {CAT_PT.get(cat, cat)}",
                      13, "#e6edf3", 600))
    for d in range(dm):
        parts.append(cells(10, y0 + d * (size + 2), vec[:, d], lim, size, names=[f"{n} · dimensão {d + 1}" for n in names]))
    cx = 10 + j * (size + 2)
    parts.append(f"<rect x='{cx - 2}' y='{y0 - 2}' width='{size + 4}' height='{dm * (size + 2) + 2}' rx='3' fill='none' "
                 "stroke='#7ee8c2' stroke-width='2'/>")
    xv = 10 + V * (size + 2) + 40
    parts.append(arrow(xv - 32, y0 + dm * (size + 2) / 2, xv - 6, y0 + dm * (size + 2) / 2))
    parts.append(text(xv, y0 - 8, f"vetor de {item}", 13, "#e6edf3", 600))
    for d in range(dm):
        v = vec[j, d]
        parts.append(f"<rect x='{xv}' y='{y0 + d * (size + 2)}' width='{size}' height='{size}' rx='2' fill='{div_color(v, lim)}'/>")
        parts.append(text(xv + size + 8, y0 + d * (size + 2) + size - 3, f"{v:+.3f}".replace(".", ","), 12, "#c9d1d9"))
    parts.append(text(10, y0 + dm * (size + 2) + 26, f"one-hot · E = a coluna de {item}: a rede troca {V} números (quase todos "
                      f"zero) por {dm} números densos, que o treino ajusta como qualquer outro peso.", 12))
    parts.append("</svg>")
    return "".join(parts)


def context_svg(tr: dict, drv: str) -> str:
    """Do embedding ao estado inicial: os vetores das categorias e as estáticas viram o contexto, h₀ e c₀."""
    st_ = tr["drivers"][drv]["static"]
    cats, sx = st_["categories"], st_["static_x"]
    parts = [SVG_HEAD.format(h=290, label="do embedding ao estado inicial")]
    parts.append(text(10, 18, "Entradas estáticas do piloto nesta corrida", 13, "#e6edf3", 600))
    y, conc = 34, []
    for c, v in cats.items():
        parts.append(text(10, y + 12, f"{CAT_PT.get(c, c)}: {v['value']}", 12, "#c9d1d9"))
        parts.append(cells(250, y, v["vector"], 1.5, label=f"{CAT_PT.get(c, c)} · dimensão"))
        conc += v["vector"]
        y += 24
    for name, v in sx.items():
        val = raw_text(name, v["raw"]) if v["raw"] is not None else ""
        parts.append(text(10, y + 12, f"{FEATURE_PT.get(name, name)}: {val} (padronizado {v['z']:+.2f})".replace(".", ","), 12, "#c9d1d9"))
        parts.append(cells(250, y, [v["z"]], 1.5, label=FEATURE_PT.get(name, name)))
        conc.append(v["z"])
        y += 24
    parts.append(arrow(345, 110, 385, 110))
    parts.append(text(395, 54, f"concatenação ({len(conc)})", 13, "#e6edf3", 600))
    parts.append(cells(395, 62, conc, 1.5, 14, label="entrada do contexto"))
    parts.append(text(395, 116, "linear + tanh", 12))
    parts.append(arrow(500, 122, 500, 142))
    parts.append(text(395, 160, f"contexto ({len(st_['context'])})", 13, "#e6edf3", 600))
    parts.append(cells(395, 168, st_["context"], 1, 14, label="contexto"))
    parts.append(text(395, 206, "entra também em cada volta", 12))
    parts.append(text(395, 222, "do encoder e do decoder", 12))
    parts.append(arrow(690, 178, 740, 90))
    parts.append(arrow(690, 182, 740, 200))
    parts.append(text(750, 54, "h₀ = tanh(linear 16 → 32): a saída inicial", 13, "#e6edf3", 600))
    parts.append(cells(750, 62, np.array(st_["h0"]) / 100, 1, 18, 16, label="h₀"))
    parts.append(text(750, 166, "c₀ = linear 16 → 32: a memória inicial", 13, "#e6edf3", 600))
    parts.append(cells(750, 174, np.array(st_["c0"]) / 100, 1, 18, 16, label="c₀"))
    parts.append(text(10, 280, "A rede começa cada corrida com uma memória que já sabe onde, com quem e em que era ela é: "
                      "antes da primeira volta, o estado depende só dessas entradas estáticas.", 12))
    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------ figuras
def neighbours_figure(e: dict, item: str) -> go.Figure:
    names, vec = e["names"], np.array(e["vectors"])
    keep = [i for i, n in enumerate(names) if n != "<unk>"]
    v = vec[names.index(item)]
    sims = {names[i]: float(vec[i] @ v / (np.linalg.norm(vec[i]) * np.linalg.norm(v) + 1e-9)) for i in keep}
    order = sorted(sims, key=sims.get, reverse=True)
    show = order[:11] + (order[-5:] if len(order) > 16 else [])
    show = list(dict.fromkeys(show))[::-1]
    fig = go.Figure(go.Bar(x=[sims[s] for s in show], y=show, orientation="h",
                           marker=dict(color=["#d29922" if s == item else (C["lstm"] if sims[s] > 0 else C["gru"]) for s in show],
                                       cornerradius=3),
                           hovertemplate="%{y}: cosseno %{x:.2f}<extra></extra>"))
    fig.update_xaxes(title_text=f"similaridade de cosseno com {item}", range=[-1.05, 1.05])
    fig = base_layout(fig, 40 + 22 * len(show), "dark", top=16)
    fig.update_layout(hovermode="closest", showlegend=False, margin=dict(l=150))
    return fig


def input_heatmap(t: dict, feats: list[str], lap_i: int) -> go.Figure:
    z = np.array(t["x"]).T                                         # (variáveis, voltas)
    labels = [FEATURE_PT.get(f, f) for f in feats]
    hover = [[f"{labels[j]} · volta {t['laps'][i]}: {raw_text(feats[j], t['raw'][i][j])} (padronizado {z[j, i]:+.2f})"
              for i in range(z.shape[1])] for j in range(z.shape[0])]
    fig = go.Figure(go.Heatmap(z=z, x=t["laps"], y=labels, zmin=-2.5, zmax=2.5, text=hover, hoverinfo="text",
                               colorscale=[[0, "#3987e5"], [0.5, "#1c2128"], [1, "#e3a03a"]],
                               colorbar=dict(title=dict(text="padronizado", font=dict(color=C["muted"])), tickfont=dict(color=C["muted"]))))
    fig.add_vline(x=t["laps"][lap_i], line=dict(color="#e6edf3", width=1.5))
    n_obs = len([f for f in feats if f in OBSERVED])
    fig.add_hline(y=n_obs - 0.5, line=dict(color="#7d8590", width=1, dash="dot"))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=10.5))
    fig.update_xaxes(title_text="volta")
    fig = base_layout(fig, 600, "dark", top=20)
    fig.update_layout(hovermode="closest", margin=dict(l=170))
    return fig


def units_heatmap(t: dict, q: str) -> go.Figure:
    a = np.array(t["enc"][q], dtype=float).T / 100                 # (unidades, voltas)
    order = np.argsort(a.mean(axis=1))[::-1]
    a = a[order]
    name, kd = QUANT[q]
    scale = ([[0, "#0d1117"], [0.33, "#14533f"], [0.66, "#199e70"], [1, "#7ee8c2"]] if kd == "gate"
             else [[0, "#3987e5"], [0.5, "#1c2128"], [1, "#e3a03a"]])
    lim = 1.0 if q != "c" else max(1.0, float(np.percentile(np.abs(a), 98)))
    zr = (0, 1) if kd == "gate" else (-lim, lim)
    fig = go.Figure(go.Heatmap(z=a, x=t["laps"], y=[f"u{u + 1}" for u in order], zmin=zr[0], zmax=zr[1], colorscale=scale,
                               colorbar=dict(tickfont=dict(color=C["muted"])),
                               hovertemplate="volta %{x} · unidade %{y}: %{z:.2f}<extra></extra>"))
    add_events(fig, t)
    fig.update_yaxes(title_text="unidades (ordenadas pela média)", showticklabels=False)
    fig.update_xaxes(title_text="volta")
    fig = base_layout(fig, 420, "dark", top=20)
    fig.update_layout(hovermode="closest")
    return fig


def add_events(fig: go.Figure, t: dict) -> None:
    for i, lap in enumerate(t["laps"]):
        if t["pit_in"][i]:
            fig.add_vline(x=lap, line=dict(color="#e6edf3", width=1, dash="dash"))
        if t["neutralised"][i]:
            fig.add_vrect(x0=lap - 0.5, x1=lap + 0.5, fillcolor="rgba(125,133,144,0.25)", line_width=0)


def gate_means_figure(t: dict) -> go.Figure:
    fig = go.Figure()
    for q, col, name in (("f", "#d29922", "esquecimento f"), ("i", C["lstm"], "entrada i"), ("o", C["gru"], "saída o")):
        m = np.array(t["enc"][q], dtype=float).mean(axis=1) / 100
        fig.add_trace(go.Scatter(x=t["laps"], y=m, name=name, mode="lines", line=dict(color=col, width=2),
                                 hovertemplate=f"volta %{{x}} · {name}: %{{y:.2f}}<extra></extra>"))
    c = np.abs(np.array(t["enc"]["c"], dtype=float) / 100).mean(axis=1)
    fig.add_trace(go.Scatter(x=t["laps"], y=c, name="|c| médio", mode="lines", line=dict(color=C["ink2"], width=1.5, dash="dot"),
                             hovertemplate="volta %{x} · |c| médio: %{y:.2f}<extra></extra>"))
    add_events(fig, t)
    fig.update_yaxes(title_text="média das 32 unidades")
    fig.update_xaxes(title_text="volta")
    return base_layout(fig, 320, "dark", top=40)


def biggest_changes(t: dict) -> list[str]:
    """As voltas em que a memória mais mudou e o que aconteceu nelas."""
    c = np.array(t["enc"]["c"], dtype=float) / 100
    dc = np.r_[np.abs(c[0] - np.array(t["static"]["c0"]) / 100).mean(), np.abs(np.diff(c, axis=0)).mean(axis=1)]
    out = []
    for i in np.argsort(dc)[::-1][:4]:
        what = [w for w, flag in (("entrada no box", t["pit_in"][i]), ("saída do box", t["pit_out"][i]),
                                  ("SC/VSC", t["neutralised"][i])) if flag]
        if i == 0:
            what.append("a largada")
        elif t["neutralised"][i - 1] and not t["neutralised"][i]:
            what.append("a volta depois do SC/VSC")
        out.append(f"volta {t['laps'][i]} (|Δc| médio {dc[i]:.2f}{': ' + ', '.join(what) if what else ''})".replace(".", ","))
    return out


def neutralised_effect(t: dict) -> str:
    """Média dos portões f e i nas voltas de SC/VSC contra as voltas limpas, calculada do traço."""
    sc = np.array(t["neutralised"], bool)
    clean = np.array(t["clean"], bool) & ~sc
    if sc.sum() == 0 or clean.sum() == 0:
        return ""
    f = np.array(t["enc"]["f"], dtype=float).mean(axis=1) / 100
    i = np.array(t["enc"]["i"], dtype=float).mean(axis=1) / 100
    num = lambda v: f"{v:.2f}".replace(".", ",")
    return (f" Nas {int(sc.sum())} voltas de SC/VSC, o esquecimento médio fica em {num(f[sc].mean())} (máximo "
            f"{num(f[sc].max())}) e a entrada em {num(i[sc].mean())} (mínimo {num(i[sc].min())}), contra {num(f[clean].mean())} e "
            f"{num(i[clean].mean())} nas voltas limpas: a rede tende a segurar a memória e a escrever menos quando a volta "
            "não diz nada sobre o ritmo.")


# ------------------------------------------------------------------ player
def player_html(tr: dict, drv: str) -> str:
    t = tr["drivers"][drv]
    feats = tr["features"]["observed"] + tr["features"]["known"]
    meta = {"hidden": tr["hidden"], "horizon": tr["horizon"], "n_observed": len(tr["features"]["observed"]),
            "features": [{"name": f, "pt": FEATURE_PT.get(f, f), "kind": kind(f)} for f in feats]}
    html = PLAYER.read_text(encoding="utf-8")
    return (html.replace("/*__TRACE__*/null", json.dumps(t, separators=(",", ":")).replace("</", "<\\/"))
                .replace("/*__META__*/null", json.dumps(meta, ensure_ascii=False).replace("</", "<\\/")))


OBSERVED: set[str] = set()


# ------------------------------------------------------------------ aba
def render() -> None:
    runs = data.runs("lstm")
    if not runs:
        st.info("Ainda não há runs da LSTM em runs/.")
        return
    run_id = runs[0]
    tr, k = trace(run_id), card(run_id)
    if tr is None or k is None:
        st.info(f"Falta o traço da LSTM: rode `python -m modeling.model_card runs/{run_id}` e "
                f"`python -m modeling.model_trace runs/{run_id}`.")
        return
    OBSERVED.clear()
    OBSERVED.update(tr["features"]["observed"])
    feats = tr["features"]["observed"] + tr["features"]["known"]
    drivers = list(tr["drivers"])
    final = {d: next((p for p in reversed(t["position"]) if p), None) for d, t in tr["drivers"].items()}
    st.markdown(f"**A LSTM por dentro, numa corrida de teste: {tr['race']}.** A rede não viu esta corrida no treino. Os "
                f"números são da semente {tr['member']} do ensemble (`{run_id}`), rodada passo a passo com a conta da "
                f"célula feita à mão a partir dos pesos e conferida com a do PyTorch; a previsão publicada é a média das "
                f"{tr['members']} redes.")
    drv = st.radio("Piloto", drivers, horizontal=True, key="extras_driver",
                   format_func=lambda d: f"{d} · {tr['drivers'][d]['team']} ({final[d]}º)" if final[d] else d)
    t = tr["drivers"][drv]

    emb, ingest, inside, race = st.tabs(["Embeddings", "Da volta ao tensor", "Dentro da célula LSTM", "A corrida pelos portões"])

    with emb:
        st.markdown("Circuito, piloto, equipe-ano e regulamento são categorias: não têm ordem nem distância natural. Em vez "
                    "de um vetor one-hot (uma posição por categoria, um único 1), a rede usa um **embedding**: cada "
                    "categoria vira um vetor curto de números, aprendido junto com o resto da rede. Categorias que a rede "
                    "trata de forma parecida acabam com vetores parecidos.")
        c1, c2 = st.columns([1, 2])
        cat = c1.radio("Categoria", list(k["embeddings"]), format_func=lambda c: CAT_PT.get(c, c), key="extras_cat")
        e = k["embeddings"][cat]
        if "vectors" not in e:
            st.info(f"A ficha do modelo é antiga: rode `python -m modeling.model_card runs/{run_id}` de novo.")
            return
        options = [n for n in e["names"] if n != "<unk>"]
        default = t["static"]["categories"][cat]["value"]
        item = c2.selectbox(CAT_PT.get(cat, cat).capitalize(), options,
                            index=options.index(default) if default in options else 0, key=f"extras_item_{cat}")
        st.markdown(onehot_svg(e, cat, item), unsafe_allow_html=True)
        if e["dims"] > 2:
            c1, c2 = st.columns([2, 3])
            with c1:
                st.markdown(f"**Os vizinhos de {item}**")
                chart(neighbours_figure(e, item))
                st.caption("Cosseno entre os vetores: 1 é a mesma direção, 0 nada em comum, −1 o oposto. Mostra os mais "
                           "parecidos e, embaixo, os mais diferentes.")
            with c2:
                st.markdown(f"**Todos em 2 dimensões (PCA dos {e['dims']} números)**")
                chart(embedding_scatter(e, cat, highlight=item, height=440))
                st.caption("Pontos próximos: vetores parecidos. A PCA perde parte da informação (o título dos eixos diz "
                           "quanto cada componente explica). <unk> é o vetor de quem não estava no treino.")
        else:
            st.caption("O regulamento tem 2 dimensões: o vetor já é o ponto no plano (aba LSTM, Embeddings).")
        st.markdown(f"**Do embedding ao estado inicial da LSTM ({drv} em {tr['race'].split(' ', 1)[1]})**")
        st.markdown(context_svg(tr, drv), unsafe_allow_html=True)

    with ingest:
        st.markdown("A cada volta, o encoder recebe um vetor de 30 números: 19 **observados** (o que aconteceu na volta: "
                    "ritmo, setores, velocidades, gaps, clima, bandeiras) e 11 **conhecidos** (o que se sabe antes: pneu, "
                    "idade, stint, paradas, progresso), mais os 16 do contexto. Os numéricos são padronizados com a média e "
                    "o desvio do treino (e cortados em ±10 desvios); os booleanos entram como 0 ou 1.")
        lap = st.select_slider("Volta", options=t["laps"], value=t["laps"][min(20, len(t["laps"]) - 1)], key="extras_lap")
        i = t["laps"].index(lap)
        c1, c2 = st.columns([2, 3])
        with c1:
            rows = [{"grupo": "observada" if f in OBSERVED else "conhecida", "variável": FEATURE_PT.get(f, f),
                     "valor": raw_text(f, t["raw"][i][j]), "entra na rede": t["x"][i][j]} for j, f in enumerate(feats)]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=560,
                         column_config={"entra na rede": st.column_config.NumberColumn(format="%.2f")})
        with c2:
            st.markdown(f"**A sequência que o encoder lê: {len(t['laps'])} voltas × {len(feats)} variáveis**")
            chart(input_heatmap(t, feats, i))
            st.caption("Cada coluna é uma volta, na ordem em que a rede lê. Acima da linha pontilhada, as observadas; "
                       "abaixo, as conhecidas. A linha branca marca a volta escolhida. No treino, 32 sequências como esta "
                       "formam um lote, um tensor de 32 × voltas × 46 (com o contexto); as corridas mais curtas são "
                       "completadas com zeros no fim, que não vazam porque o encoder só olha para trás.")
        nxt = t["laps"][i + 1: i + 11]
        st.markdown(f"**Do fim da volta {lap}, a previsão:** o decoder recebe só as 11 conhecidas das voltas "
                    f"{nxt[0]}–{nxt[-1]} (a idade do pneu andando, o progresso da corrida, as paradas, se houver) e o "
                    "contexto. O alvo de cada passo é o ritmo relativo daquela volta: tempo / referência − 1." if nxt else
                    f"**Volta {lap}** é a última: não há previsão a partir dela.")

    with inside:
        st.markdown("A célula LSTM a cada volta: as entradas à esquerda, os quatro portões embaixo, a memória c em cima e a "
                    "saída h à direita. As grades têm 32 quadradinhos, um por unidade do estado. Em **Encoder**, a rede lê "
                    "a corrida; em **Decoder**, ela desenrola as 10 voltas seguintes a partir do estado do encoder. "
                    "Passe o mouse num quadradinho para seguir uma unidade e ver a conta.")
        components.html(player_html(tr, drv), height=1180, scrolling=False)
        st.caption("Na linha do tempo: tempos de volta (cor do composto; vazados, as voltas que não são limpas), as médias "
                   "dos portões f, i e o, as paradas (tracejado) e SC/VSC (faixas cinza). Clique para ir a uma volta.")

    with race:
        q = st.radio("Mostrar", list(QUANT), format_func=lambda x: QUANT[x][0], horizontal=True, key="extras_quant")
        st.markdown(f"**{QUANT[q][0].capitalize()} das 32 unidades do encoder, volta a volta ({drv})**")
        chart(units_heatmap(t, q))
        st.markdown("**As médias ao longo da corrida**")
        chart(gate_means_figure(t))
        big = biggest_changes(t)
        st.caption("Tracejado: entrada no box; faixas cinza: SC/VSC. A memória mudou mais em " + "; ".join(big) + "." +
                   neutralised_effect(t) + " Cada unidade aprende o seu papel sozinha: algumas acompanham a idade do pneu, outras reagem às "
                   "paradas ou às neutralizações; a rede não recebe nenhum rótulo sobre isso.")
