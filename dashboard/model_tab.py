"""Aba GRU: a rede da v0 (modelo ao vivo em São Paulo) contra o baseline ingênuo.

Subabas: a arquitetura e a célula GRU; o treino e o teste (dados, divisão, ciclo de treino, curvas e
hiperparâmetros); a avaliação do ritmo; a dos duelos; e exemplos de previsto × real. O que a aba LSTM mostra
igual fica em dashboard/nets.py.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import data, nets
from modeling.figures import (THEMES, base_layout, coverage_by_horizon, grouped_bars, mae_by_horizon, stint_forecasts,
                              training_curve)

SPLIT_LABEL = {"val": "validação", "test": "teste"}


def tile(col, label: str, value: str, note: str = "") -> None:
    col.markdown(f"<div class='tile'><div class='tl'>{label}</div><div class='tv'>{value}</div>"
                 f"<div class='tn'>{note}</div></div>", unsafe_allow_html=True)


def race_table(g: dict, n: dict) -> pd.DataFrame:
    rows = []
    for split in ("val", "test"):
        for race, m in g["splits"][split]["by_race"].items():
            ref = n["splits"][split]["by_race"].get(race, {})
            rows.append({"divisão": SPLIT_LABEL[split], "corrida": race, "MAE GRU (s)": m["mae_s"],
                         "MAE ingênuo (s)": ref.get("mae_s"), "melhora": 1 - m["mae_s"] / ref["mae_s"] if ref else None,
                         "cobertura p10–p90": m.get("coverage_80"), "voltas avaliadas": m["n"]})
    return pd.DataFrame(rows)


# Os gráficos desta aba só dependem dos runs, da corrida e do piloto escolhidos: ficam guardados entre as
# execuções. Montar uma figura do Plotly é a parte cara (na demo, que roda o Python no navegador, ainda mais).
@st.cache_resource(max_entries=8, show_spinner=False)
def summary_figures(gru_id: str, naive_id: str) -> dict:
    G, N = data.run_files(gru_id), data.run_files(naive_id)
    g, n = G["metrics"], N["metrics"]
    gt, nt = g["splits"]["test"], n["splits"]["test"]
    by_h = {m: {"races": {SPLIT_LABEL[s]: {"by_h": {int(h): v["mae_s"] for h, v in r["splits"][s]["by_h"].items()}}
                          for s in ("val", "test")}} for m, r in (("gru", g), ("naive", n))}
    cov = {s: {int(h): v["coverage_80"] for h, v in g["splits"][s]["by_h"].items()} for s in ("val", "test")}
    comps = [c for c in ("SOFT", "MEDIUM", "HARD") if c in gt["by_compound"]]
    cats, keys = ["mesmo stint (tarefa A)", "depois da parada (tarefa B)"], ["True", "False"]
    return {
        "by_h": mae_by_horizon(by_h, ["validação", "teste"], theme="dark"),
        "coverage": coverage_by_horizon(cov),
        "training": training_curve(G["history"]) if "history" in G else None,
        "compound": grouped_bars(comps, {"gru": [gt["by_compound"][c]["mae_s"] for c in comps],
                                         "naive": [nt["by_compound"][c]["mae_s"] for c in comps]}, "MAE (s)"),
        "same_stint": grouped_bars(cats, {"gru": [gt["by_same_stint"][k]["mae_s"] for k in keys],
                                          "naive": [nt["by_same_stint"][k]["mae_s"] for k in keys]}, "MAE (s)"),
    }


@st.cache_resource(max_entries=32, show_spinner=False)
def example_figure(gru_id: str, naive_id: str, race: str, drv: str):
    gp, npred = data.run_predictions(gru_id), data.run_predictions(naive_id)
    laps = data.race_laps(race)
    anchors = list(range(10, int(laps["lap"].max()), 10))
    preds = {"gru": gp[gp["race_label"] == race], "naive": npred[npred["race_label"] == race]}
    return stint_forecasts(laps, preds, [drv], anchors, [f"{drv} · {race}"], theme="dark"), anchors


def sweep_table(cfg: dict) -> pd.DataFrame | None:
    """Busca que escolheu os hiperparâmetros (summary.csv da pasta dos membros), só na divisão do modelo."""
    paths = (cfg.get("ensemble") or {}).get("member_paths") or []
    if not paths:
        return None
    path = data.RUNS / paths[0].split("/")[0] / "summary.csv"
    if not path.exists():
        return None
    s = pd.read_csv(path)
    split = paths[0].split("/")[1].split("_")[1] if "_split" in paths[0] else None
    return s[s["split"] == split] if split and "split" in s else s


def sweep_figure(s: pd.DataFrame, chosen: tuple) -> go.Figure:
    C = THEMES["dark"]
    g = (s.groupby(["hidden", "dropout", "lr"])
         .agg(pin=("val_pinball", "mean"), sd=("val_pinball", "std"), mae=("val_mae", "mean"), ep=("best_epoch", "mean"),
              params=("n_params", "first"), n=("seed", "size")).reset_index().sort_values("pin", ascending=False))
    fmt = lambda v: f"{v:g}".replace(".", ",")
    labels = [f"estado {h} · dropout {fmt(d)} · taxa {fmt(lr)}" for h, d, lr in zip(g["hidden"], g["dropout"], g["lr"])]
    colors = [C["gru"] if (h, d, lr) == chosen else C["muted"] for h, d, lr in zip(g["hidden"], g["dropout"], g["lr"])]
    fig = go.Figure(go.Scatter(x=g["pin"], y=labels, mode="markers", marker=dict(size=11, color=colors),
                               error_x=dict(type="data", array=g["sd"].fillna(0), color=C["muted"], thickness=1.2),
                               customdata=np.c_[g["mae"], g["ep"], g["params"], g["n"]],
                               hovertemplate="%{y}<br>pinball %{x:.4f} s · MAE %{customdata[0]:.3f} s<br>"
                                             "melhor época média %{customdata[1]:.1f} · %{customdata[2]:,} parâmetros · "
                                             "%{customdata[3]} sementes<extra></extra>"))
    fig.update_xaxes(title_text="perda pinball na validação (s), média ± desvio entre sementes")
    fig = base_layout(fig, 60 + 34 * len(g), "dark", top=24)
    fig.update_layout(hovermode="closest", margin=dict(l=250), showlegend=False)
    return fig


def render() -> None:
    grus, naives = data.runs("gru"), data.runs("naive")
    if not grus or not naives:
        st.info("Ainda não há runs em runs/. Rode `python -m modeling.naive` e `python -m modeling.gru`.")
        return
    c1, c2 = st.columns(2)
    gru_id = c1.selectbox("Run da GRU", grus, key="gru_run")
    naive_id = c2.selectbox("Run do ingênuo (referência)", naives, key="naive_run")
    G, N = data.run_files(gru_id), data.run_files(naive_id)
    g, n, cfg = G["metrics"], N["metrics"], G["config"]
    gt, nt = g["splits"]["test"], n["splits"]["test"]

    names = lambda split: ", ".join(r.split(" ", 1)[1] for r in g["splits"][split]["by_race"])
    st.subheader(f"Teste: {names('test')}")
    st.caption(f"Corridas que a rede não viu no treino nem na escolha da época. A validação, usada para escolher a "
               f"época, foi {names('val')}.")
    cols = st.columns(5)
    tile(cols[0], "MAE GRU", f"{gt['overall']['mae_s']:.3f} s", f"ingênuo {nt['overall']['mae_s']:.3f} s")
    tile(cols[1], "Melhora sobre o ingênuo", f"{gt['skill_vs_reference']['overall']:+.0%}",
         f"de {gt['skill_vs_reference']['by_h']['1']:+.0%} (h=1) a {gt['skill_vs_reference']['by_h']['10']:+.0%} (h=10)")
    tile(cols[2], "Cobertura p10–p90", f"{gt['overall']['coverage_80']:.0%}", "alvo: 80%")
    tile(cols[3], "Depois de uma parada", f"{gt['by_same_stint']['False']['mae_s']:.2f} s",
         f"ingênuo {nt['by_same_stint']['False']['mae_s']:.2f} s")
    ens = cfg.get("ensemble")
    if ens:
        k, epochs = len(ens["members"]), ens["best_epochs"]
        tile(cols[4], "Modelo (ensemble)", f"{k} sementes",
             f"média dos quantis · {k} × {ens['n_params_member']:,} parâmetros".replace(",", ".") +
             f" · melhores épocas {min(epochs)}–{max(epochs)} · {cfg['train_seconds'] / 60:.0f} min de treino")
    else:
        tile(cols[4], "Modelo", f"{cfg['n_params']:,} parâmetros".replace(",", "."),
             f"melhor época {cfg['best_epoch']} · {cfg['train_seconds'] / 60:.1f} min de treino")

    k = nets.card(gru_id)
    figs = summary_figures(gru_id, naive_id)
    arch, train, ev, duel, ex = st.tabs(["Arquitetura", "Treino e teste", "Avaliação: ritmo", "Avaliação: duelos", "Exemplos"])

    with arch:
        if k is None:
            st.info(f"Falta a ficha do modelo: rode `python -m modeling.model_card runs/{gru_id}`.")
        else:
            st.markdown(nets.architecture_svg(k), unsafe_allow_html=True)
            st.caption("O mesmo encoder–decoder da LSTM, com células GRU. A previsão feita ao fim da volta t parte do estado "
                       "do encoder naquela volta; o decoder recebe só o que se sabe das voltas futuras (pneu, paradas, "
                       "progresso) e nunca o ritmo previsto, então os erros não se acumulam. A saída é o ritmo relativo à "
                       "melhor volta do piloto no quali; vezes essa referência, vira tempo de volta.")
            nets.layers_table(k)
            st.markdown("**A célula GRU**")
            c1, c2 = st.columns([3, 2])
            with c1:
                st.latex(r"""\begin{aligned}
r_t &= \sigma(W_r x_t + U_r h_{t-1} + b_r) && \text{portão de reset}\\
z_t &= \sigma(W_z x_t + U_z h_{t-1} + b_z) && \text{portão de atualização}\\
n_t &= \tanh\big(W_n x_t + r_t \odot (U_n h_{t-1} + b_{hn}) + b_{in}\big) && \text{candidato}\\
h_t &= (1 - z_t) \odot n_t + z_t \odot h_{t-1} && \text{novo estado}
\end{aligned}""")
            with c2:
                n_in = len(k["encoder"]["inputs"])
                st.markdown(f"A GRU guarda memória e saída num vetor só ($h$, {k['hidden']} números) e tem três portões. "
                            "O de atualização $z$ faz o papel dos portões de esquecimento e de entrada da LSTM, amarrados: "
                            "o que fica do estado antigo ($z$) e o que entra do candidato ($1 - z$) somam 1. O de reset "
                            "$r$ decide quanto do estado antigo entra no candidato. Com três blocos de pesos em vez de "
                            f"quatro, cada $W$ do encoder é {k['hidden']} × {n_in} e cada $U$, {k['hidden']} × {k['hidden']}: "
                            f"{nets.thousands(k['params_member'])} parâmetros por rede, contra 19.957 da LSTM de mesmo estado.")

    with train:
        nets.process_section(gru_id, k, cfg, "gru")
        if figs["training"] is not None:
            st.markdown("**Perda por época (pinball, alvo padronizado)**")
            nets.chart(figs["training"])
            if "seed" in G["history"]:
                nets.early_stop_table(G["history"], cfg["hyperparameters"]["patience"])
        st.markdown("**Hiperparâmetros**")
        nets.hyper_table(cfg["hyperparameters"])
        sw = sweep_table(cfg)
        if sw is not None:
            hp = cfg["hyperparameters"]
            st.markdown("**A escolha do tamanho, do dropout e da taxa**")
            nets.chart(sweep_figure(sw, (hp["hidden"], hp["dropout"], hp["lr"])))
            st.caption("A busca de 06/11 (modeling.sweep): estado {32, 64, 128} × dropout {0,1; 0,2} × taxa {0,001; 0,0003}, "
                       "3 sementes cada (5 nas que viraram candidatas), na mesma divisão. O critério é a perda pinball média "
                       "na validação; o teste não entra na escolha. Em azul, a escolhida.")

    with ev:
        render_eval(g, n, gt, nt, figs, ens)

    with duel:
        nets.duels_section("gru", gru_id)

    with ex:
        render_examples(gru_id, naive_id)


def render_eval(g: dict, n: dict, gt: dict, nt: dict, figs: dict, ens) -> None:
    st.markdown("**Erro por horizonte**")
    st.plotly_chart(figs["by_h"], width="stretch", config={"displaylogo": False})
    left, right = st.columns(2)
    with left:
        st.markdown("**Calibração do intervalo p10–p90 por horizonte**")
        st.plotly_chart(figs["coverage"], width="stretch", config={"displaylogo": False})
        o = gt["overall"]
        st.caption(f"No teste, {o['below_p10']:.0%} das voltas ficaram abaixo do p10 (ideal 10%) e {o['below_p90']:.0%} "
                   f"abaixo do p90 (ideal 90%). Largura média do intervalo: {o['width_s']:.2f} s.")
    with right:
        st.markdown("**Erro por composto (teste)**")
        st.plotly_chart(figs["compound"], width="stretch", config={"displaylogo": False})
    left, right = st.columns(2)
    with left:
        st.markdown("**Mesmo stint × depois de uma parada (teste)**")
        st.plotly_chart(figs["same_stint"], width="stretch", config={"displaylogo": False})
    with right:
        st.markdown("**Ao vivo**")
        st.caption("A GRU foi o modelo ao vivo no GP de São Paulo (8/11), com chuva no começo: nas voltas limpas em pneu "
                   "liso, MAE de 1,115 s contra 1,534 s do ingênuo; em pneu de chuva, fora do domínio de treino, os erros "
                   "chegam a 10 s. O relatório está em docs/race_reports/2026_sao_paulo.md.")
    st.markdown("**Por corrida**")
    st.dataframe(race_table(g, n), hide_index=True, width="stretch",
                 column_config={"MAE GRU (s)": st.column_config.NumberColumn(format="%.3f"),
                                "MAE ingênuo (s)": st.column_config.NumberColumn(format="%.3f"),
                                "melhora": st.column_config.NumberColumn(format="percent"),
                                "cobertura p10–p90": st.column_config.NumberColumn(format="percent")})


def render_examples(gru_id: str, naive_id: str) -> None:
    st.markdown("**Previsto × real, volta a volta**")
    gp = data.run_predictions(gru_id)
    # uma linha por corrida antes de ordenar: percorrer as 73 mil previsões é lento, ainda mais no navegador
    races = gp[["split", "race_id", "race_label"]].drop_duplicates().sort_values(["split", "race_id"])["race_label"].tolist()
    c1, c2 = st.columns(2)
    race = c1.selectbox("Corrida", races, index=races.index("2026 Austin") if "2026 Austin" in races else 0, key="ex_race")
    laps = data.race_laps(race)
    final = laps.sort_values("lap").groupby("driver").tail(1).sort_values(["position", "lap"], ascending=[True, False])
    have = set(gp.loc[gp["race_label"] == race, "driver"])
    drivers = [d for d in final["driver"] if d in have]
    drv = c2.selectbox("Piloto (pela posição final)", drivers, key="ex_driver")
    fig, anchors = example_figure(gru_id, naive_id, race, drv)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    st.caption(f"Previsões feitas ao fim das voltas {', '.join(map(str, anchors))}, cada uma para as 10 voltas seguintes. "
               "Pontos: tempos reais das voltas limpas. Linhas pontilhadas: entrada nos boxes. Faixas cinza: SC/VSC.")
