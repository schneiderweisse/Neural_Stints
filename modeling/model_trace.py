"""Traço da LSTM por dentro, volta a volta, para a aba Extras: o que entra, o que cada portão faz e o que sai.

Para alguns pilotos de uma corrida de teste, roda um membro do ensemble (a semente 1, a mesma dos embeddings
da ficha do modelo) passo a passo, com a conta da célula feita à mão a partir dos pesos:

    i = σ(W_i x + U_i h + b_i)   f = σ(W_f x + U_f h + b_f)   g = tanh(W_g x + U_g h + b_g)
    o = σ(W_o x + U_o h + b_o)   c' = f ⊙ c + i ⊙ g           h' = o ⊙ tanh(c')

e confere que o h e o c batem com os da nn.LSTM. Grava, por piloto:

- o caminho das categorias: o índice de cada uma, o vetor do embedding, as estáticas numéricas, o contexto
  (linear + tanh) e o estado inicial h₀, c₀ que sai dele;
- por volta do encoder: as entradas (valor bruto e o valor padronizado que a rede recebe) e os portões i, f,
  g, o, a memória c e a saída h das 32 unidades;
- por volta de origem t: o decoder desenrolado nas 10 voltas seguintes (portões, c e h a cada passo) e a
  saída p10/p50/p90 em segundos, deste membro e do ensemble (a média dos quantis das 5 redes, que é a
  previsão publicada), mais o tempo real.

Os valores entre 0 e 1 (portões) e entre −1 e 1 (g, h) vão como inteiros em centésimos, para o arquivo
caber na demo. Saída: runs/<run>/trace.json (o painel não roda PyTorch).

Uso, a partir da pasta Neural_Stints:
    .venv/Scripts/python -m modeling.model_trace runs/lstm_20261120_ens5 [--race "2026 Austin"] [--drivers ANT LEC NOR]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from modeling.frame import align_to_dataset, prepared_laps
from modeling.gru import Batches, Seq2SeqGRU, unk_categories
from pipeline.sequences import dataset_paths, load

MEMBER = 0            # semente 1
GATES = ("i", "f", "g", "o")


def lstm_step(x, h, c, w_ih, w_hh, b):
    """Um passo da célula LSTM, com os portões à mostra (ordem do PyTorch: i, f, g, o)."""
    z = x @ w_ih.T + h @ w_hh.T + b
    zi, zf, zg, zo = z.chunk(4, dim=-1)
    i, f, g, o = torch.sigmoid(zi), torch.sigmoid(zf), torch.tanh(zg), torch.sigmoid(zo)
    c = f * c + i * g
    h = o * torch.tanh(c)
    return {"i": i, "f": f, "g": g, "o": o, "c": c, "h": h}


def weights(lstm: torch.nn.LSTM) -> tuple:
    return lstm.weight_ih_l0, lstm.weight_hh_l0, lstm.bias_ih_l0 + lstm.bias_hh_l0


def cents(a) -> list:
    """Valores em centésimos, como inteiros (portões, g e h ficam entre −100 e 100)."""
    return np.rint(np.asarray(a, dtype=float) * 100).astype(int).tolist()


def r(a, k=3) -> list:
    return np.round(np.asarray(a, dtype=float), k).tolist()


def trace_driver(models, ck, d, meta, laps, unk, seq: int) -> dict:
    model = models[MEMBER]
    cfg = ck["members"][MEMBER]["config"]
    y_mean, y_std = cfg["target_normalization"]["mean"], cfg["target_normalization"]["std"]
    H, n_obs = meta["horizon"], len(meta["observed"])
    bt = Batches(d, y_mean, y_std, H, meta["min_context"], unk).make(np.array([seq]))
    lo, hi = d["offsets"][seq], d["offsets"][seq + 1]
    n = int(hi - lo)
    rows = laps.iloc[lo:hi]

    with torch.no_grad():
        # contexto: embeddings + estáticas numéricas -> linear + tanh -> h0, c0
        cat = bt["cat"][0]
        embs = [e(cat[i:i + 1])[0] for i, e in enumerate(model.embs)]
        ctx = model.context(torch.cat(embs + [bt["sx"][0]])[None])[0]
        h, c = torch.tanh(model.h0(ctx)), model.c0(ctx)
        h0, c0 = h.clone(), c.clone()
        enc_in = torch.cat([bt["enc"][0, :n], ctx.expand(n, -1)], dim=1)
        w_ih, w_hh, b = weights(model.encoder)
        enc = {k: [] for k in GATES + ("c", "h")}
        states = []
        for t in range(n):
            s = lstm_step(enc_in[t], h, c, w_ih, w_hh, b)
            h, c = s["h"], s["c"]
            states.append((h, c))
            for k in enc:
                enc[k].append(s[k])
        # confere com a nn.LSTM do modelo
        hs, cs = model.encode(enc_in[None], ctx[None])
        err = max((hs[0] - torch.stack([s[0] for s in states])).abs().max().item(),
                  (cs[0] - torch.stack([s[1] for s in states])).abs().max().item())
        assert err < 1e-4, f"a conta à mão não bate com a nn.LSTM: {err}"

        # decoder: de cada origem t (fim da volta t), as voltas t+1..t+H que existem na corrida
        known, ref = bt["known"][0], bt["ref"][0]
        w_ih, w_hh, b = weights(model.decoder)
        ens = [m(bt["enc"], bt["known"], bt["cat"], bt["sx"], H)[0] for m in models]     # (L-1, H, 3) cada
        ens = torch.stack(ens).mean(0) * y_std + y_mean                                     # média dos quantis
        dec = []
        for t in range(1, n):
            steps = min(H, n - t)
            hh, cc = states[t - 1]
            x = torch.cat([known[t:t + steps], ctx.expand(steps, -1)], dim=1)
            rec = {k: [] for k in GATES + ("c", "h")}
            q = []
            for k in range(steps):
                s = lstm_step(x[k], hh, cc, w_ih, w_hh, b)
                hh, cc = s["h"], s["c"]
                for key in rec:
                    rec[key].append(cents(s[key]))
                q.append(model.quantiles(model.head(hh)[None])[0])
            q = torch.stack(q) * y_std + y_mean                                             # ritmo relativo
            rl = ref[t - 1, :steps]                                                          # referência das voltas t+1..
            dec.append({"t": int(d["lap"][lo + t - 1]), **rec,
                        "q": r((q + 1) * rl[:, None], 3), "ens": r((ens[t - 1, :steps] + 1) * rl[:, None], 3)})

    names = meta["observed"] + meta["known"]
    raw = rows[names].astype(float)
    x = bt["enc"][0, :n].numpy()
    lap_time = rows["lap_time"].astype(float)
    out = {
        "driver": str(rows["driver"].iloc[0]), "team": str(rows["team"].iloc[0]), "race": str(rows["race_label"].iloc[0]),
        "laps": rows["lap"].astype(int).tolist(),
        "lap_time": [None if pd.isna(v) else round(float(v), 3) for v in lap_time],
        "clean": rows["clean"].astype(bool).tolist(),
        "compound": rows["compound"].astype(str).tolist(), "tyre_life": rows["tyre_life"].fillna(0).astype(int).tolist(),
        "pit_in": rows["pit_in"].astype(bool).tolist(), "pit_out": rows["pit_out"].astype(bool).tolist(),
        "neutralised": rows["neutralised"].astype(bool).tolist(),
        "position": [None if pd.isna(v) else int(v) for v in rows["position"]],
        "x": r(x, 2), "raw": [[None if pd.isna(v) else round(float(v), 4) for v in row] for row in raw.to_numpy()],
        "static": {
            "categories": {c: {"value": meta["vocabs"][c][int(cat[i])], "index": int(cat[i]), "vector": r(embs[i], 4)}
                           for i, c in enumerate(meta["static_cat"])},
            "static_x": {name: {"raw": round(float(rows[name].iloc[0]), 4) if name in rows else None,
                                "z": round(float(bt["sx"][0, j]), 3)} for j, name in enumerate(meta["static_x"])},
            "context": r(ctx, 3), "h0": cents(h0), "c0": cents(c0),
        },
        "enc": {k: [cents(v) for v in vals] for k, vals in enc.items()},
        "dec": dec,
    }
    return out


def build(run_dir: Path, race: str, drivers: list[str]) -> Path:
    ck = torch.load(run_dir / "model.pt", weights_only=False)
    models = []
    for m in ck["members"]:
        args = m["model_args"]
        if args.get("cell", "gru") != "lstm":
            sys.exit("o traço é da célula LSTM; este run é de GRU")
        net = Seq2SeqGRU(args["n_obs"], args["n_known"], args["vocab_sizes"], args["emb_dims"], args["n_static_x"],
                         args["hidden"], args["context"], args["dropout"], "lstm")
        net.load_state_dict(m["state_dict"])
        models.append(net.eval())
    d, meta = load(*dataset_paths(ck["members"][0]["config"].get("dataset", "dataset")))
    laps = align_to_dataset(prepared_laps(), d)
    unk = {meta["static_cat"].index(c): [meta["vocabs"][c].index(v) for v in names]
           for c, names in unk_categories(d, meta, None, []).items()}
    race_id = next((k for k, v in meta["race_labels"].items() if v == race), None)
    if race_id is None:
        sys.exit(f"corrida {race!r} fora do dataset")
    seq_index = {str(s): i for i, s in enumerate(d["seq_id"])}
    out = {"run": run_dir.name, "member": MEMBER + 1, "members": len(models), "hidden": models[0].h0.out_features,
           "horizon": meta["horizon"], "race": race, "split": str(d["seq_split"][seq_index[f"{race_id}_{drivers[0]}"]]),
           "features": {"observed": meta["observed"], "known": meta["known"], "static_cat": meta["static_cat"],
                        "static_x": meta["static_x"], "context": models[0].context[0].out_features},
           "drivers": {}}
    for drv in drivers:
        seq = seq_index.get(f"{race_id}_{drv}")
        if seq is None:
            sys.exit(f"{drv} não correu {race}")
        out["drivers"][drv] = trace_driver(models, ck, d, meta, laps, unk, seq)
    path = run_dir / "trace.json"
    path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return path


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="pasta do run da LSTM em runs/, com model.pt")
    ap.add_argument("--race", default="2026 Austin", help="corrida de validação ou teste (rótulo do dataset)")
    ap.add_argument("--drivers", nargs="+", default=["ANT", "LEC", "NOR"])
    args = ap.parse_args()
    path = build(args.run, args.race, args.drivers)
    tr = json.loads(path.read_text(encoding="utf-8"))
    print(f"{path}: {tr['race']} ({tr['split']}), semente {tr['member']}, {path.stat().st_size / 1e6:.2f} MB")
    for drv, t in tr["drivers"].items():
        f = np.array(t["enc"]["f"]) / 100
        print(f"  {drv}: {len(t['laps'])} voltas, {len(t['dec'])} origens; esquecimento médio {f.mean():.2f}, "
              f"contexto {t['static']['context'][:4]}…")


if __name__ == "__main__":
    main()
