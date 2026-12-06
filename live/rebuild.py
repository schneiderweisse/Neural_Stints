"""Reconstrói a gravação de uma corrida que não foi gravada ao vivo, a partir do TracingInsights.

Quando o gravador não rodou durante a corrida, o feed não volta mais: o f1-dash só lê ao vivo, e o
arquivo oficial do live timing pede login. Mas o TracingInsights publica, horas depois, as voltas de cada
piloto (com o horário de sessão de cada volta, setor, entrada e saída do box), o clima, as mensagens do
race control e, na pasta da telemetria, a linha do tempo das bandeiras e do status da sessão. Com isso,
este script escreve um recording.jsonl no formato do gravador (live/recorder.py), e o resto do processo
roda como numa corrida gravada:

1. a gravação reconstruída vai para data/live/<ano>_<circuito>_race/recording.jsonl;
2. o live.reader a lê como se fosse o feed e grava laps.parquet e session.json;
3. o previsor (live.predict) prevê cada volta só com as voltas anteriores, como ao vivo, e grava
   predictions.parquet.

O que o feed reconstruído tem: a cronometragem atualizada em cada passagem pela linha e no fim de cada
setor (tempo de volta e de setor com roxo e verde, speed traps, posição, gap ao líder e intervalo para o
carro da frente, voltas, paradas, box e abandono), os pneus de cada stint, as bandeiras, o clima, o race
control, o número da volta e o Heartbeat a cada 15 s. Não tem os minissetores, a telemetria (CarData.z),
a posição no mapa (Position.z, que está na aba Replay pela telemetria) nem as trocas de posição no meio da
volta: as posições mudam na linha de chegada. O grid vem da ordem dos carros na largada calculada pelo
Replay (pipeline/race_replay.py), que precisa rodar antes.

Os gaps seguem a regra do treino (pipeline/race_laps.add_gaps): o intervalo é a diferença de horário na
linha para o carro da frente na mesma volta; o gap ao líder vira "1 LAP" quando o líder já completou
uma volta a mais, como no feed.

O SessionInfo leva "_rebuilt": "TracingInsights", que o live.reader copia para o session.json. É por ele
que o painel mostra que a corrida e as previsões foram refeitas depois, e não ao vivo.

Uso, a partir da pasta Neural_Stints (antes: fetch_tracinginsights, fetch_telemetry --event e race_replay):
    .venv/Scripts/python -m live.rebuild 2026 "Abu Dhabi Grand Prix"
    .venv/Scripts/python -m live.rebuild 2026 "Abu Dhabi Grand Prix" --no-predict    # só gravação e voltas
"""
import argparse
import base64
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from live import reader
from live.feed import ReplaySource, merge
from live.laps import session_key

ROOT = Path(__file__).resolve().parents[1]
LAPTIMES = ROOT / "data" / "raw" / "tracinginsights"
TEL = ROOT / "telemetry" / "tracinginsights"
REPLAY = ROOT / "data" / "processed" / "replay"
LIVE = ROOT / "data" / "live"
BEFORE_START = 600.0     # s: a gravação começa 10 min antes da largada, como um gravador aberto antes da corrida
AFTER_END = 300.0        # s depois da bandeirada
HEARTBEAT = 15.0         # s, como a F1
PIT_OUT_HOLD = 15.0      # s com PitOut depois da saída do box, se o setor 1 não fechar antes


def num(v):
    """'None', None e NaN -> None; o resto como veio."""
    if v is None or v == "None" or (isinstance(v, float) and np.isnan(v)):
        return None
    return v


def fmt_lap(t: float | None) -> str:
    if t is None:
        return ""
    m, s = divmod(round(t, 3), 60)
    return f"{int(m)}:{s:06.3f}" if m else f"{s:.3f}"


def fmt_gap(g: float) -> str:
    return f"+{g:.3f}"


def iso(t0: datetime, ses: float) -> str:
    return (t0 + timedelta(seconds=ses)).isoformat(timespec="microseconds") + "0Z"


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# ------------------------------------------------------------------ entrada

def load(year: int, event: str) -> dict:
    race = LAPTIMES / str(year) / event / "Race"
    info_path = TEL / str(year) / event / "Race" / "session_info.json"
    if not race.exists():
        sys.exit(f"{race} não existe: rode antes py pipeline/fetch_tracinginsights.py {year}")
    if not info_path.exists():
        sys.exit(f"{info_path} não existe: rode antes py pipeline/fetch_telemetry.py {year} --event \"{event}\"")
    laps = {}
    for f in sorted(race.glob("*/laptimes.json")):
        raw = json.loads(f.read_text(encoding="utf-8"))
        n = len(raw["lap"])
        rows = [{k: num(v[i]) for k, v in raw.items() if isinstance(v, list) and len(v) == n} for i in range(n)]
        for i, r in enumerate(rows):          # idade do pneu que falta (às vezes um stint inteiro): conta a partir da anterior
            if r.get("life") is None:
                prev = rows[i - 1] if i else {}
                same = prev.get("stint") == r.get("stint") and prev.get("life") is not None
                r["life"] = prev["life"] + 1 if same else 1
        if rows:
            laps[str(rows[0]["dNum"])] = rows
    drivers = json.loads((race / "drivers.json").read_text(encoding="utf-8"))["drivers"]
    return {"laps": laps, "drivers": {str(d["dn"]): d for d in drivers},
            "rcm": json.loads((race / "rcm.json").read_text(encoding="utf-8")),
            "weather": json.loads((race / "weather.json").read_text(encoding="utf-8")),
            "info": json.loads(info_path.read_text(encoding="utf-8"))}


def grid_order(year: int, event: str, numbers: list[str]) -> list[str]:
    """Ordem dos carros na largada, pelo progresso de cada um no Replay (o grid fica atrás da linha)."""
    path = REPLAY / f"{year}_{slug(event.removesuffix(' Grand Prix'))}.json"
    if not path.exists():
        sys.exit(f"{path} não existe: rode antes .venv/Scripts/python -m pipeline.race_replay {year} \"{event}\"")
    rp = json.loads(path.read_text(encoding="utf-8"))
    meta, drv = rp["meta"], rp["drivers"]
    order = np.frombuffer(base64.b64decode(rp["order"]), dtype=np.uint8).reshape(-1, len(drv))
    k = int(round((meta["start"] - meta["t0"]) / meta["dt"]))
    grid = [str(drv[i]["number"]) for i in order[min(k, len(order) - 1)]]
    return grid + [n for n in numbers if n not in grid]


# ------------------------------------------------------------------ feed

class Feed:
    """Eventos (horário de sessão, prioridade, tópico, dados), ordenados no fim."""

    def __init__(self):
        self.events = []

    def add(self, t: float, topic: str, data: dict, prio: int = 5) -> None:
        self.events.append((t, prio, len(self.events), topic, data))

    def timing(self, t: float, num: str, line: dict, prio: int = 5) -> None:
        self.add(t, "TimingData", {"Lines": {num: line}}, prio)


def build(year: int, event: str) -> tuple[dict, list, dict]:
    """Estado inicial, mensagens e um resumo; os horários são de sessão (s desde t0_date)."""
    src = load(year, event)
    info, laps = src["info"], src["laps"]
    t0 = datetime.fromisoformat(info["t0_date"])
    start = float(info["session_start_time"])
    total = int(info["total_laps"])
    status_t = dict(zip(info["session_status"]["Status"], info["session_status"]["Time"]))
    finished = float(status_t.get("Finished", max(r["sesT"] for rows in laps.values() for r in rows)))
    rec0, rec1 = start - BEFORE_START, max(status_t.get("Ends", finished), finished) + AFTER_END
    numbers = sorted(set(laps) | set(src["drivers"]), key=int)
    grid = grid_order(year, event, numbers)
    feed = Feed()

    # SessionInfo, DriverList e pneus iniciais
    session_info = dict(info["session_info"], _rebuilt="TracingInsights")
    driver_list = {}
    for line, n in enumerate(grid, 1):
        d = src["drivers"].get(n, {})
        first = (laps.get(n) or [{}])[0]
        driver_list[n] = {"RacingNumber": n, "BroadcastName": f"{(d.get('fn') or ' ')[0]} {str(d.get('ln', '')).upper()}",
                          "FullName": f"{d.get('fn', '')} {str(d.get('ln', '')).upper()}".strip(),
                          "Tla": d.get("driver") or first.get("drv"), "Line": line,
                          "TeamName": d.get("team") or first.get("team"), "TeamColour": d.get("tc", "7d8590"),
                          "FirstName": d.get("fn"), "LastName": d.get("ln"), "HeadshotUrl": d.get("url")}

    def stint_entry(row: dict) -> dict:
        start_laps = max(int(row.get("life") or 1) - 1, 0)
        return {"LapFlags": 0, "Compound": str(row.get("compound") or "UNKNOWN").upper(),
                "New": "true" if row.get("fresh") else "false", "TyresNotChanged": "0",
                "TotalLaps": start_laps, "StartLaps": start_laps}

    timing_lines, app_lines = {}, {}
    for line, n in enumerate(grid, 1):
        rows = laps.get(n) or []
        starts_in_pit = bool(rows) and rows[0].get("pout") is not None and rows[0].get("pin") is None
        timing_lines[n] = {"RacingNumber": n, "Line": line, "Position": str(line), "ShowPosition": True,
                           "GapToLeader": "", "IntervalToPositionAhead": {"Value": "", "Catching": False},
                           "NumberOfPitStops": 0, "InPit": starts_in_pit, "PitOut": False, "Retired": False,
                           "Stopped": False, "Status": 0,
                           "Sectors": [{"Value": "", "Status": 0} for _ in range(3)],
                           "Speeds": {k: {"Value": ""} for k in ("I1", "I2", "FL", "ST")},
                           "BestLapTime": {"Value": ""}, "LastLapTime": {"Value": ""}}
        app_lines[n] = {"RacingNumber": n, "Line": line, "GridPos": str(line),
                        "Stints": [stint_entry(rows[0])] if rows else []}

    # passagens pela linha, para posições e gaps
    crossings = sorted((r["sesT"], n, int(r["lap"])) for n, rows in laps.items() for r in rows if r.get("sesT") is not None)
    at_line = {(n, lap): t for t, n, lap in crossings}
    last_crossing = {n: max(t for t, m, _ in crossings if m == n) for n in laps}
    # abandono: quem não recebeu a bandeirada. Se a última volta já não tem posição (o carro parou na pista e a
    # volta só fecha no papel), sai da classificação antes dela; se não, um minuto depois, como no feed
    retired_at = {}
    for n, t in last_crossing.items():
        if t < finished - 1e-6:
            retired_at[n] = t - 0.01 if laps[n][-1].get("pos") is None else t + 60.0

    # melhores pessoais e da sessão, para roxo e verde
    best_lap, best_sector = {}, {}
    overall_lap, overall_sector = None, [None, None, None]

    def flags(value, personal, overall):
        pf = value is not None and (personal is None or value <= personal)
        of = value is not None and (overall is None or value <= overall)
        return pf, of

    sector_events = []
    for n, rows in laps.items():
        prev_s = [None, None, None]
        pitstops = 0
        for i, r in enumerate(rows):
            lap = int(r["lap"])
            times = [r.get("s1T"), r.get("s2T"), r.get("sesT")]
            values = [r.get("s1"), r.get("s2"), r.get("s3")]
            for k in range(3):                             # setor sem horário: o valor chega com a passagem
                if times[k] is not None:
                    sector_events.append((times[k], k, n, lap, values[k], prev_s[k] if k else None))
            prev_s = values
            # box
            if r.get("pin") is not None:
                feed.timing(r["pin"], n, {"InPit": True, "PitOut": False}, prio=3)
            if r.get("pout") is not None:
                if lap > 1 or r.get("pin") is not None:
                    pitstops += 1
                feed.timing(r["pout"], n, {"InPit": False, "PitOut": True, "NumberOfPitStops": pitstops}, prio=3)
                end = r.get("s1T") if (r.get("s1T") or 0) > r["pout"] else r["pout"] + PIT_OUT_HOLD
                feed.timing(end, n, {"PitOut": False}, prio=4)
                if i > 0 and r.get("stint") != rows[i - 1].get("stint"):
                    k = len({x.get("stint") for x in rows[:i]})
                    feed.add(r["pout"], "TimingAppData", {"Lines": {n: {"Stints": {str(k): stint_entry(r)}}}}, prio=3)
            # idade do pneu na linha (um instante antes da passagem, para chegar junto com ela)
            if r.get("sesT") is not None and r.get("life") is not None:
                k = len({x.get("stint") for x in rows[:i + 1]}) - 1
                feed.add(r["sesT"] - 0.001, "TimingAppData",
                         {"Lines": {n: {"Stints": {str(k): {"TotalLaps": int(r["life"])}}}}}, prio=4)

    # setores (com roxo e verde) e passagens, na ordem do tempo
    sector_events.sort(key=lambda e: (e[0], e[1]))
    row_of = {(n, int(r["lap"])): r for n, rows in laps.items() for r in rows}
    done = {n: 0 for n in numbers}          # voltas completadas
    last_t = {n: None for n in numbers}     # horário da última passagem
    positions = {n: i for i, n in enumerate(grid, 1)}
    for t, k, n, lap, value, prev in sector_events:
        r = row_of[(n, lap)]
        upd = {}
        if value is not None:
            pf, of = flags(value, best_sector.get((n, k)), overall_sector[k])
            best_sector[(n, k)] = min(value, best_sector.get((n, k)) or value)
            overall_sector[k] = min(value, overall_sector[k] or value)
            sector = {"Value": fmt_lap(value), "PersonalFastest": pf, "OverallFastest": of}
        else:
            sector = {"Value": ""}
        if k == 0:                                         # setor 1 fechado: os outros dois ficam com o valor anterior
            row_prev = row_of.get((n, lap - 1)) or {}
            upd["Sectors"] = {"0": sector, "1": {"Value": "", "PreviousValue": fmt_lap(row_prev.get("s2"))},
                              "2": {"Value": "", "PreviousValue": fmt_lap(row_prev.get("s3"))}}
            if r.get("vi1") is not None:
                upd["Speeds"] = {"I1": {"Value": str(int(round(r["vi1"])))}}
        elif k == 1:
            upd["Sectors"] = {"1": sector}
            sp = {}
            if r.get("vi2") is not None:
                sp["I2"] = {"Value": str(int(round(r["vi2"])))}
            if r.get("vst") is not None:
                sp["ST"] = {"Value": str(int(round(r["vst"])))}
            if sp:
                upd["Speeds"] = sp
        if k < 2:
            feed.timing(t, n, upd)
            continue
        # passagem pela linha: setor 3, tempo da volta, posição e gaps, tudo numa mensagem só
        if r.get("sesT") is None:
            continue
        done[n], last_t[n] = lap, t
        lap_time = r.get("time")
        pf, of = flags(lap_time, best_lap.get(n, (None,))[0], overall_lap)
        sectors = {"2": sector}
        for j, (tcol, vcol) in enumerate((("s1T", "s1"), ("s2T", "s2"))):
            if r.get(tcol) is None:                        # setor sem horário: vem na linha (vazio se não houver)
                sectors[str(j)] = {"Value": fmt_lap(r.get(vcol))}
        line = {"Sectors": sectors, "NumberOfLaps": lap,
                "LastLapTime": {"Value": fmt_lap(lap_time), "PersonalFastest": pf, "OverallFastest": of}}
        if lap_time is not None and not r.get("del"):
            if pf:
                best_lap[n] = (lap_time, lap)
                line["BestLapTime"] = {"Value": fmt_lap(lap_time), "Lap": lap}
            overall_lap = min(lap_time, overall_lap or lap_time)
        # speed traps: o que não veio no fim do setor chega na linha; sem medida na volta (volta de box), vazio,
        # como no TracingInsights (sem isso, o valor da volta anterior ficaria)
        sp = {"FL": {"Value": str(int(round(r["vfl"]))) if r.get("vfl") is not None else ""}}
        for key, col, tcol in (("I1", "vi1", "s1T"), ("I2", "vi2", "s2T"), ("ST", "vst", "s2T")):
            if r.get(col) is None or r.get(tcol) is None:
                sp[key] = {"Value": str(int(round(r[col]))) if r.get(col) is not None else ""}
        line["Speeds"] = sp
        if n in retired_at and t >= retired_at[n]:         # carro já fora: só fecha a volta, sem posição nem gap
            feed.timing(t, n, line, prio=5)
            continue
        # classificação na linha: mais voltas, depois quem passou antes; abandonos no fim
        racing = [m for m in numbers if m not in retired_at or retired_at[m] > t]
        out = [m for m in numbers if m not in racing]
        order = sorted(racing, key=lambda m: (-done[m], last_t[m] if last_t[m] is not None else 1e12, positions[m]))
        order += sorted(out, key=lambda m: (-done[m], -(last_t[m] or 0)))
        new_pos = {m: i for i, m in enumerate(order, 1)}
        p = new_pos[n]
        leader = order[0]
        if p == 1:
            line["GapToLeader"] = f"LAP {min(lap + 1, total)}"
            line["IntervalToPositionAhead"] = {"Value": f"LAP {min(lap + 1, total)}", "Catching": False}
        else:
            ahead = order[p - 2]
            lapped = done[leader] - lap
            t_lead = at_line.get((leader, lap))
            if lapped >= 1 and at_line.get((leader, lap + 1), 1e12) <= t:
                line["GapToLeader"] = f"{lapped} LAP" + ("S" if lapped > 1 else "")
            elif t_lead is not None:
                line["GapToLeader"] = fmt_gap(t - t_lead)
            t_ahead = at_line.get((ahead, lap))
            if t_ahead is not None:
                line["IntervalToPositionAhead"] = {"Value": fmt_gap(t - t_ahead), "Catching": False}
        for m, q in new_pos.items():                       # posições que mudaram (as dos outros também)
            if q != positions[m] or m == n:
                upd_m = line if m == n else {}
                upd_m.update({"Position": str(q), "Line": q})
                if m != n:
                    feed.timing(t, m, upd_m, prio=6)
                feed.add(t, "DriverList", {m: {"Line": q}}, prio=6)
                feed.add(t, "TimingAppData", {"Lines": {m: {"Line": q}}}, prio=6)
        positions = new_pos
        feed.timing(t, n, line, prio=5)
        if p == 1 and lap < total:
            feed.add(t, "LapCount", {"CurrentLap": lap + 1}, prio=6)

    # abandonos
    for n, t in retired_at.items():
        feed.timing(t, n, {"Retired": True, "Stopped": True, "InPit": False, "PitOut": False}, prio=3)

    # bandeiras, status da sessão, clima, race control e Heartbeat
    ts = info["track_status"]
    for t, s, msg in zip(ts["Time"], ts["Status"], ts["Message"]):
        feed.add(float(t), "TrackStatus", {"Status": str(s), "Message": msg}, prio=2)
    for s, t in zip(info["session_status"]["Status"], info["session_status"]["Time"]):
        feed.add(float(t), "SessionStatus", {"Status": s}, prio=2)
    w = src["weather"]
    for i, t in enumerate(w["wT"]):
        feed.add(float(t), "WeatherData", {
            "AirTemp": f"{w['wAT'][i]:.1f}", "Humidity": f"{w['wH'][i]:.1f}", "Pressure": f"{w['wP'][i]:.1f}",
            "Rainfall": "1" if w["wR"][i] else "0", "TrackTemp": f"{w['wTT'][i]:.1f}",
            "WindDirection": str(int(w["wWD"][i])), "WindSpeed": f"{w['wWS'][i]:.1f}"}, prio=2)
    rcm = src["rcm"]
    messages = []
    for i in range(len(rcm["time"])):
        utc = datetime.fromisoformat(str(rcm["time"][i])[:26])
        m = {"Utc": utc.isoformat(timespec="seconds"), "Lap": int(rcm["lap"][i]), "Category": rcm["cat"][i],
             "Message": rcm["msg"][i]}
        for key, col in (("Flag", "flag"), ("Scope", "scope"), ("Status", "status"), ("RacingNumber", "dNum")):
            if num(rcm[col][i]) is not None:
                m[key] = str(rcm[col][i])
        if num(rcm["sector"][i]) is not None:
            m["Sector"] = int(float(rcm["sector"][i]))
        messages.append(((utc - t0).total_seconds(), m))
    messages.sort(key=lambda x: x[0])
    for i, (t, m) in enumerate(messages):
        feed.add(t, "RaceControlMessages", {"Messages": {str(i): m}}, prio=1)
    t = rec0
    while t <= rec1:
        feed.add(t, "Heartbeat", {"Utc": iso(t0, t)}, prio=0)
        t += HEARTBEAT

    # estado inicial: tudo o que aconteceu antes de a gravação começar
    initial = {"SessionInfo": session_info, "DriverList": driver_list,
               "TimingData": {"Lines": timing_lines, "Withheld": False},
               "TimingAppData": {"Lines": app_lines}, "LapCount": {"CurrentLap": 1, "TotalLaps": total},
               "RaceControlMessages": {"Messages": [m for t, m in messages if t < rec0]},
               "Heartbeat": {"Utc": iso(t0, rec0)}}
    events = sorted(feed.events)
    for t, _p, _i, topic, data in events:
        if t < rec0 and topic != "RaceControlMessages":
            initial[topic] = merge(initial.get(topic), json.loads(json.dumps(data)))
    messages_out = [(t, topic, data) for t, _p, _i, topic, data in events if rec0 <= t <= rec1]
    summary = {"start": start, "finished": finished, "rec0": rec0, "rec1": rec1, "grid": grid,
               "retired": {n: round(t, 1) for n, t in retired_at.items()}, "t0": t0}
    return initial, messages_out, summary


def write(initial: dict, messages: list, rec0: float, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(initial, ensure_ascii=False, separators=(",", ":")) + "\n")
        for t, topic, data in messages:
            ms = str(max(0, int(round((t - rec0) * 1000))))
            f.write(json.dumps({"type": 1, "target": "feed", "arguments": [topic, data, ms]},
                               ensure_ascii=False, separators=(",", ":")) + "\n")
    return len(messages)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("year", type=int)
    ap.add_argument("event", help='nome do GP no TracingInsights, por exemplo "Abu Dhabi Grand Prix"')
    ap.add_argument("--no-predict", action="store_true", help="só a gravação e as voltas, sem as previsões")
    ap.add_argument("--force", action="store_true", help="refaz uma gravação reconstruída que já existe")
    args = ap.parse_args()

    initial, messages, s = build(args.year, args.event)
    key = session_key(initial)
    folder = LIVE / key
    path = folder / "recording.jsonl"
    if folder.exists():
        info = json.loads((folder / "session.json").read_text(encoding="utf-8")) if (folder / "session.json").exists() else {}
        if not info.get("_rebuilt") and any(folder.glob("recording*.jsonl")):
            sys.exit(f"{folder} já tem uma gravação feita ao vivo; nada foi alterado")
        if not args.force:
            sys.exit(f"{folder} já existe; use --force para refazer a reconstrução")
        for f in ["laps.parquet", "predictions.parquet", "session.json"]:
            (folder / f).unlink(missing_ok=True)
    n = write(initial, messages, s["rec0"], path)
    print(f"{path.relative_to(ROOT)}: {n:,}".replace(",", ".") +
          f" mensagens, de {s['rec0'] - s['start']:+.0f} s a {s['rec1'] - s['start']:+.0f} s da largada")
    print("grid:", " ".join(initial["DriverList"][m]["Tla"] for m in s["grid"]))
    if s["retired"]:
        print("abandonos:", ", ".join(f"{initial['DriverList'][m]['Tla']} ({t - s['start']:.0f} s após a largada)"
                                      for m, t in s["retired"].items()))

    tracker = reader.run(ReplaySource(path, interval=3.0), LIVE, quiet=True)
    print(f"live.reader: {len(tracker.rows)} voltas em {tracker.session}")
    if args.no_predict:
        return
    import pandas as pd
    from live.predict import LivePredictor
    pred = LivePredictor(folder)
    k = pred.replay_all(pd.read_parquet(folder / "laps.parquet"))
    print(f"previsor ({pred.run_dir.name}, referência: {pred.ref_source}): " + f"{k:,}".replace(",", ".") +
          f" previsões -> {pred.save().relative_to(ROOT)}")


if __name__ == "__main__":
    main()
