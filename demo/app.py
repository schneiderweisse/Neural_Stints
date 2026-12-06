"""Demo do painel do Neural Stints, para o GitHub Pages.

Roda no navegador com stlite (Streamlit em WebAssembly), sem servidor. Tem as mesmas abas do painel
completo (dashboard/), menos a parte ao vivo: as corridas gravadas, o Replay (corrida pela telemetria e
duelos previstos pela rede), os Stints, o modelo ao vivo por dentro (LSTM), o ajuste do primeiro modelo
(GRU e Tarefas A e B) e a LSTM volta a volta, portão a portão (Extras). A leitura do f1-dash durante
as sessões e a aba Mapa, que só funciona ao vivo, ficam no painel completo.

No site, este arquivo vira demo_app.py na raiz de app.zip, ao lado de dashboard/, live/, modeling/ e
dos dados de demo/files (ver demo/build.py). Para testar fora do navegador, a partir de Neural_Stints:
    .venv/Scripts/python demo/build.py site
    e abra demo/_site/index.html por um servidor local (ver demo/README.md)
"""
import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dashboard import extras_tab, layout, live_tab, lstm_tab, model_tab, replay_tab, stints_tab, tasks_tab  # noqa: E402

REPO = "https://github.com/schneiderweisse/Neural_Stints"

st.set_page_config(page_title="Neural Stints · demo", page_icon="🏁", layout="wide")
layout.inject_css()
# marca em texto no lugar do logo da F1, que é marca registrada; o logo da UnB vai junto (assets/)
layout.header(layout.F1_MARK, layout.logo("unb_logo", 44, "Universidade de Brasília", HERE / "assets"))
st.markdown(f"<div class='demo-note'>Demonstração do painel, rodando inteiramente no navegador, com tudo o que o "
            "painel completo tem, menos a parte ao vivo (a leitura do feed durante as sessões e o mapa ao vivo). "
            "Em <b>Corridas gravadas</b>, os GPs do Catar, de Las Vegas e de São Paulo de 2026, com as previsões que a rede "
            "fez ao vivo a cada volta; o de Abu Dhabi, que não foi gravado ao vivo e foi reconstruído depois, com as "
            "previsões refeitas volta a volta; e o GP da Alemanha de 2019. Em <b>Replay</b>, as corridas de Abu Dhabi, do "
            "Catar e de Las Vegas em time-lapse no mapa, "
            "pela telemetria, acompanhando um piloto, e os duelos que a rede previu, com o que aconteceu de fato. "
            "Em <b>Stints</b>, um stint de um piloto (o médio de Verstappen em Las Vegas, por exemplo), com os tempos reais "
            "e a projeção da rede. <b>LSTM</b> abre o modelo ao vivo: arquitetura, portões, embeddings, treino e teste, "
            "e a avaliação do ritmo e dos duelos. <b>GRU</b> mostra o primeiro modelo do mesmo jeito, e <b>Tarefas A e "
            "B</b>, os dois tipos de previsão nas corridas de validação e teste. Em <b>Extras</b>, a LSTM por dentro numa "
            "corrida de teste: os embeddings, os dados que entram e a célula volta a volta, portão a portão. "
            f"Relatório da corrida: <a href='{live_tab.RACE_REPORT}'>GP de São Paulo</a>. "
            f"Código e documentação: <a href='{REPO}'>github.com/schneiderweisse/Neural_Stints</a>."
            "</div>", unsafe_allow_html=True)

# só a seção aberta roda: no navegador, rodar todas a cada clique deixava a demo lenta
layout.keep_widget_state()
SECTIONS = {"Corridas gravadas": lambda: live_tab.render(demo=True), "Replay": replay_tab.render,
            "Stints": stints_tab.render, "LSTM": lstm_tab.render, "GRU": model_tab.render,
            "Tarefas A e B": tasks_tab.render, "Extras": extras_tab.render}
SECTIONS[layout.section_nav(list(SECTIONS))]()

layout.footer()
