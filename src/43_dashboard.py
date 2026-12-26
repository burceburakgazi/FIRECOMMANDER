"""FIRECOMMANDER | Step 43. Interactive dashboard: prediction -> zone risk -> crews.

    .venv/Scripts/python.exe -m streamlit run src/43_dashboard.py

Needs the Step 40 reference models and the Step 41 outputs.
Shows clean development tiles only; eval.zarr is not opened.
"""
import importlib
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import zarr

final = importlib.import_module("37_final_eval")
alloc = importlib.import_module("41_allocation")
clean = importlib.import_module("40_train_clean")

NAME, SEEDS = "v5b_n6000", final.SEEDS
RESULTS = alloc.OUT / f"{NAME}_seeds{'-'.join(map(str, SEEDS))}"
ZONE_NAMES = [f"{row}{col}" for row in "ABCD" for col in range(1, 5)]
BLUE, RED, YELLOW, ORANGE, INK, GRID = "#2a78d6", "#e34948", "#eda100", "#eb6834", "#0b0b0b", "#eeede9"
ORANGES = [[0, "#fde3c4"], [0.35, "#f6a04d"], [0.7, "#d9590b"], [1, "#7a2b00"]]
STRATEGIES = {
    "U-Net prediction": "U-Net tahmini",
    "today's fire + 2 px margin": "Bugünkü yangın + 2 km",
    "persistence (today's fire)": "Bugünkü yangın",
    "random zones": "Rastgele",
}
# key: (title, unit, color scale, conversion from the stored value)
LAYERS = {
    "PrevFireMask": ("Bugünkü yangın", "", [[0, "#f0efec"], [1, "#d03b3b"]], lambda v: v),
    "elevation": ("Yükseklik", "m", "Greys", lambda v: v),
    "NDVI": ("Bitki örtüsü (NDVI)", "", "Greens", lambda v: v / 10000),
    "erc": ("Yanıcılık indeksi (ERC)", "", "Oranges", lambda v: v),
    "pdsi": ("Kuraklık (PDSI)", "", "RdBu", lambda v: v),
    "population": ("Nüfus yoğunluğu", "kişi/km²", "Purples", lambda v: v),
    "tmmx": ("En yüksek sıcaklık", "°C", "Reds", lambda v: v - 273.15),
    "tmmn": ("En düşük sıcaklık", "°C", "Reds", lambda v: v - 273.15),
    "sph": ("Özgül nem", "g/kg", "Blues", lambda v: v * 1000),
    "pr": ("Yağış", "mm", "Blues", lambda v: v),
    "vs": ("Rüzgâr hızı", "m/s", "Teal", lambda v: v),
    "th": ("Rüzgâr yönü", "°", "Twilight", lambda v: v % 360),
}
COMPASS = ["kuzey", "kuzeydoğu", "doğu", "güneydoğu", "güney", "güneybatı", "batı", "kuzeybatı"]


@st.cache_resource(show_spinner="Modeller yükleniyor...")
def load_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return alloc.load_models(NAME, SEEDS, device), device


@st.cache_data(show_spinner="Senaryolar hazırlanıyor...")
def load_index():
    with np.load(RESULTS / "dev_allocations.npz") as f:
        tiles = f["tile"]
    with np.load(RESULTS / "calibration.npz") as f:
        calibration = f["x"], f["y"]
    group = zarr.open_group(str(final.NDWS / "train.zarr"), mode="r")
    today = group["PrevFireMask"].get_orthogonal_selection((tiles, slice(None), slice(None)))
    return tiles, (today == 1).sum((1, 2)), calibration, pd.read_csv(RESULTS / "comparison.csv")


@st.cache_data(show_spinner="Tahmin hesaplanıyor...")
def load_tile(tile):
    models, device = load_models()
    x, truth, valid = final.load("train", np.array([tile]))
    probability = np.interp(alloc.predict(models, x, device)[0], *load_index()[2])
    group = zarr.open_group(str(final.NDWS / "train.zarr"), mode="r")
    raw = {key: np.asarray(group[key][tile], dtype=float) for key in LAYERS}
    return raw, probability, truth[0], valid[0]


def heat(z, scale, **kwargs):
    kwargs.setdefault("showscale", False)
    return go.Heatmap(z=z, colorscale=scale, **kwargs)


def square(figure, height, title=None):
    figure.update_xaxes(visible=False, range=[-0.5, 63.5], constrain="domain")
    figure.update_yaxes(visible=False, range=[63.5, -0.5], scaleanchor="x", constrain="domain")
    figure.update_layout(height=height, margin=dict(l=0, r=0, t=30 if title else 0, b=0),
                         title=dict(text=title, font=dict(size=13)) if title else None,
                         plot_bgcolor="white")
    return figure


def hillshade(elevation):
    down, right = np.gradient(elevation)
    scale = max(float(np.hypot(down, right).std()), 1.0) * 2
    return np.clip((down + right) / scale, -1, 1)


def operation_map(raw, probability, truth, valid, crews, view):
    figure = go.Figure(heat(hillshade(raw["elevation"]), [[0, "#b7b6b0"], [1, "#fbfbf9"]],
                            zmin=-1, zmax=1, hoverinfo="skip"))
    today = raw["PrevFireMask"] == 1
    if view == "Tahmin":
        figure.add_trace(heat(
            np.where(probability >= 0.03, probability, np.nan), ORANGES, zmin=0,
            zmax=max(0.4, float(probability.max())), opacity=0.9, showscale=True,
            colorbar=dict(title="Olasılık", tickformat=".0%", thickness=12, len=0.7),
            hovertemplate="Yangın olasılığı %{z:.0%}<extra></extra>"))
    elif view == "Bugün":
        figure.add_trace(heat(np.where(today, 1, np.nan), [[0, RED], [1, RED]],
                              hovertemplate="Bugün yanıyor<extra></extra>"))
    else:  # what the prediction got right and wrong, at a 25% probability cut
        predicted, actual = probability >= 0.25, truth & valid
        for label, mask, color in (("Bildi", predicted & actual, BLUE),
                                   ("Kaçırdı", ~predicted & actual, RED),
                                   ("Boş alarm", predicted & ~actual & valid, YELLOW)):
            figure.add_trace(heat(np.where(mask, 1, np.nan), [[0, color], [1, color]],
                                  name=label, hovertemplate=f"{label}<extra></extra>"))
            figure.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=label,
                                        marker=dict(size=12, color=color, symbol="square")))
    if view != "Bugün" and today.any():
        figure.add_trace(go.Contour(
            z=today.astype(float), contours=dict(start=0.5, end=0.5, coloring="none"),
            line=dict(color=INK, width=1.5), showscale=False, showlegend=True,
            name="Bugünkü yangın sınırı", hoverinfo="skip"))
    for line in range(16, 64, 16):
        style = dict(color="#77766f", width=1, dash="dot")
        figure.add_shape(type="line", x0=line - 0.5, x1=line - 0.5, y0=-0.5, y1=63.5, line=style)
        figure.add_shape(type="line", y0=line - 0.5, y1=line - 0.5, x0=-0.5, x1=63.5, line=style)
    for zone, name in enumerate(ZONE_NAMES):
        row, col = divmod(zone, 4)
        figure.add_annotation(x=col * 16 + 0.5, y=row * 16 + 1.5, text=name, showarrow=False,
                              xanchor="left", font=dict(size=11, color="#52514e"))
    active = np.flatnonzero(crews)
    figure.add_trace(go.Scatter(
        x=active % 4 * 16 + 12, y=active // 4 * 16 + 12, mode="markers+text", name="Ekip sayısı",
        text=[str(c) for c in crews[active]], textfont=dict(color="white", size=13),
        marker=dict(size=26, color="#104281", line=dict(color="white", width=2)),
        hovertemplate="%{text} ekip<extra></extra>"))
    square(figure, 600)
    figure.update_layout(legend=dict(orientation="h", y=-0.02, x=0))
    return figure


def zone_bars(risk, crews, actual=None):
    order = np.argsort(-risk)[:8]
    names = [ZONE_NAMES[i] for i in order]
    figure = go.Figure(go.Bar(
        y=names, x=risk[order], orientation="h", name="Beklenen", marker_color=ORANGE,
        text=[f"{c} ekip" if c else "" for c in crews[order]], textposition="outside",
        cliponaxis=False, hovertemplate="%{y}: beklenen %{x:.1f} km²<extra></extra>"))
    if actual is not None:
        figure.add_trace(go.Bar(y=names, x=actual[order], orientation="h", name="Gerçek",
                                marker_color=BLUE, hovertemplate="%{y}: gerçek %{x:.0f} km²<extra></extra>"))
    figure.update_yaxes(autorange="reversed")
    figure.update_xaxes(title="Yangın alanı (km²)", gridcolor=GRID)
    figure.update_layout(height=340, margin=dict(l=0, r=50, t=10, b=0), plot_bgcolor="white",
                         barcornerradius=4, legend=dict(orientation="h", y=1.1),
                         showlegend=actual is not None)
    return figure


def crew_curve(risk, total):
    numbers = np.arange(1, 25)
    expected = max(float(risk.sum()), 1e-9)
    share = [100 * risk[0][alloc.allocate(risk, n)[0] > 0].sum() / expected for n in numbers]
    figure = go.Figure(go.Scatter(x=numbers, y=share, mode="lines", line=dict(color=BLUE, width=2),
                                  hovertemplate="%{x} ekip: %{y:.0f}%<extra></extra>"))
    figure.add_trace(go.Scatter(x=[total], y=[share[total - 1]], mode="markers", hoverinfo="skip",
                                marker=dict(size=11, color=BLUE, line=dict(color="white", width=2))))
    figure.update_xaxes(title="Ekip sayısı", gridcolor=GRID)
    figure.update_yaxes(title="Kapsanan risk (%)", range=[0, 105], gridcolor=GRID)
    figure.update_layout(height=240, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white",
                         showlegend=False)
    return figure


def scenario_picker(tiles, size):
    """Sidebar controls; returns (tile, crews, reveal)."""
    with st.sidebar:
        st.header("Senaryo")
        choice = st.segmented_control("Bugünkü yangın büyüklüğü", ["Hepsi", "Küçük", "Orta", "Büyük"],
                                      default="Hepsi", help="Küçük < 10 km², büyük > 50 km²") or "Hepsi"
        keep = {"Hepsi": size >= 0, "Küçük": size < 10, "Orta": (size >= 10) & (size <= 50),
                "Büyük": size > 50}[choice]
        options = [int(t) for t in tiles[keep]]
        areas = dict(zip(tiles.tolist(), size.tolist()))
        if st.session_state.get("tile") not in options:
            st.session_state.tile = options[int(np.argsort(size[keep])[int(len(options) * 0.8)])]

        def step(offset):
            position = options.index(st.session_state.tile)
            st.session_state.tile = options[(position + offset) % len(options)]

        def shuffle():
            st.session_state.tile = int(np.random.default_rng().choice(options))

        left, middle, right = st.columns([1, 2, 1])
        left.button("◀", on_click=step, args=(-1,), width="stretch", help="Önceki senaryo")
        middle.button("Rastgele", on_click=shuffle, width="stretch")
        right.button("▶", on_click=step, args=(1,), width="stretch", help="Sonraki senaryo")
        tile = st.selectbox(f"Karo ({len(options)} senaryo)", options, key="tile",
                            format_func=lambda t: f"#{t} · {areas[t]} km² yanıyor")
        st.header("Kaynak")
        total = st.slider("Ekip sayısı", 1, 24, alloc.CREWS)
        reveal = st.toggle("Ertesi günün gerçek sonucunu aç")
        st.caption(f"Bölge başına en fazla {alloc.CAPACITY} ekip. Ekip faydaları (0,50 / 0,25 / 0,10) "
                   "varsayımdır, ölçülmüş söndürme etkisi değildir.")
    return tile, total, reveal


def operation_tab(raw, probability, truth, valid, total, reveal):
    risk = alloc.zone_sum(probability[None])
    crews = alloc.allocate(risk, total)[0]
    fire = alloc.zone_sum((truth & valid)[None].astype(float))
    today = raw["PrevFireMask"] == 1
    top = int(np.argmax(risk[0]))

    cards = st.columns(4)
    cards[0].metric("Bugün yanan alan", f"{int(today.sum())} km²", border=True)
    cards[1].metric("Yarın beklenen", f"{risk.sum():.0f} km²", border=True)
    cards[2].metric("En riskli bölge", ZONE_NAMES[top], border=True,
                    help=f"Bu bölgede beklenen yangın alanı {risk[0, top]:.1f} km².")
    cards[3].metric("Gerçekleşen", f"{int(fire.sum())} km²" if reveal else "gizli", border=True)

    left, right = st.columns([3, 2], gap="large")
    with left:
        views = ["Tahmin", "Bugün"] + (["Tahmin ve gerçek"] if reveal else [])
        view = st.segmented_control("Harita görünümü", views, default=views[-1],
                                    key=f"view_{reveal}") if reveal else st.segmented_control(
            "Harita görünümü", views, default="Tahmin", key=f"view_{reveal}")
        view = view or "Tahmin"
        st.plotly_chart(operation_map(raw, probability, truth, valid, crews, view), width="stretch")
        note = " Karşılaştırmada olasılığı en az %25 olan pikseller tahmin sayılır."
        st.caption("Her piksel 1 km². Fareyle üzerine gelince değer görünür."
                   + (note if view == "Tahmin ve gerçek" else ""))
    with right:
        if reveal:
            if fire.sum() == 0:
                st.info("Bu senaryoda ertesi gün yangın gözlenmedi.")
            else:
                nearby = torch.nn.functional.max_pool2d(
                    torch.from_numpy(today.astype(np.float32))[None, None], 5, 1, 2)[0].numpy()
                best = (fire * alloc.CUMULATIVE[alloc.allocate(fire, total)]).sum()
                simple = alloc.allocate(alloc.zone_sum(nearby), total)
                model_score = 100 * (fire[0] * alloc.CUMULATIVE[crews]).sum() / best
                simple_score = 100 * (fire * alloc.CUMULATIVE[simple]).sum() / best
                a, b = st.columns(2)
                a.metric("Dağıtım başarısı", f"%{model_score:.0f}",
                         f"{model_score - simple_score:+.0f} puan", border=True,
                         help="Gerçek yangın bilinseydi yapılacak dağıtıma oran. Alttaki fark, "
                              "bugünkü yangının 2 km çevresine ekip gönderen basit yönteme göredir.")
                b.metric("Kapsanan yangın", f"%{100 * fire[0][crews > 0].sum() / fire.sum():.0f}",
                         border=True, help="Ekip giden bölgelerdeki gerçek yangının payı.")
        st.subheader("Bölge riskleri (ilk 8)")
        st.plotly_chart(zone_bars(risk[0], crews, fire[0] if reveal else None), width="stretch")
        st.subheader("Ekip eklemek ne kazandırır?")
        st.plotly_chart(crew_curve(risk, total), width="stretch")

    with st.expander("Tüm bölgeler (tablo)"):
        table = pd.DataFrame({"Bölge": ZONE_NAMES, "Beklenen (km²)": risk[0].round(1), "Ekip": crews})
        if reveal:
            table["Gerçek (km²)"] = fire[0].astype(int)
        st.dataframe(table.sort_values("Beklenen (km²)", ascending=False), hide_index=True,
                     width="stretch")


def layers_tab(raw):
    wind = float(np.median(raw["th"])) % 360
    cards = st.columns(5)
    cards[0].metric("En yüksek sıcaklık", f"{np.median(raw['tmmx']) - 273.15:.0f} °C", border=True)
    cards[1].metric("Rüzgâr", f"{np.median(raw['vs']):.1f} m/s", border=True,
                    help=f"{COMPASS[int((wind + 22.5) // 45) % 8]} yönünden esiyor")
    cards[2].metric("Özgül nem", f"{np.median(raw['sph']) * 1000:.1f} g/kg", border=True)
    cards[3].metric("Yağış", f"{np.median(raw['pr']):.1f} mm", border=True)
    cards[4].metric("Kuraklık (PDSI)", f"{np.median(raw['pdsi']):.1f}", border=True,
                    help="Negatif değer kurak, pozitif değer yağışlı dönem demektir.")
    st.caption(f"Modelin gördüğü 12 girdi. Kutular karonun ortanca değeridir. Rüzgâr "
               f"{COMPASS[int((wind + 22.5) // 45) % 8]} yönünden esiyor.")
    columns = st.columns(3)
    for index, (key, (title, unit, scale, convert)) in enumerate(LAYERS.items()):
        values = convert(raw[key])
        options = dict(showscale=key != "PrevFireMask", colorbar=dict(thickness=8, len=0.9),
                       hovertemplate=f"%{{z:.4g}} {unit}<extra></extra>")
        if key == "PrevFireMask":
            options.update(zmin=0, zmax=1)
        elif key == "pdsi":
            options.update(zmid=0)
        label = f"{title} ({unit})" if unit else title
        columns[index % 3].plotly_chart(square(go.Figure(heat(values, scale, **options)), 300, label),
                                        width="stretch", key=f"layer_{key}")


def experiment_label(name):
    labels = {
        "v5b_n6000": "Referans (6000 görüntü)",
        "v5b_n12447": "Tüm veri (12447)",
        "v5b_n6000_flip": "Çevirme ile artırma",
        "v5b_n6000_no-tmmx-tmmn-sph-vs": "4 hava kanalı olmadan",
        "v5b_n6000_feat": "Ek girdiler (uzaklık, eğim, rüzgâr)",
        "v5b_n6000_pw1": "Yangın ağırlığı 1",
        "v5b_n6000_wd0.1": "Güçlü ağırlık azaltma",
        "v5b_n6000_resatt": "Artık + dikkat U-Net",
        "v5b_n6000_shift": "Kaydırma ile artırma",
        "v5b_n6000_focal": "Focal kayıp",
        "v5b_n6000_wide": "İki kat geniş model",
        "v5b_n6000_narrow": "Yarı genişlikte model",
    }
    return labels.get(name, name)


def performance_tab(comparison):
    st.subheader("Ekip dağıtımı: kusursuz bilgiye oran")
    figure = go.Figure()
    for (key, label), color in zip(STRATEGIES.items(), [BLUE, "#77766f", "#b9b8b2", "#dcdbd5"]):
        rows = comparison[comparison["Strategy"] == key]
        figure.add_trace(go.Bar(
            x=[f"{c} ekip" for c in rows["Crews"]], y=rows["OfOracle"] * 100, name=label,
            marker_color=color, text=(rows["OfOracle"] * 100).round(0), textposition="outside",
            hovertemplate=label + ": %{y:.1f}%<extra></extra>"))
    figure.update_yaxes(range=[0, 108], gridcolor=GRID, title="%")
    figure.update_layout(height=360, plot_bgcolor="white", barcornerradius=4, bargroupgap=0.05,
                         margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(figure, width="stretch")
    st.caption(f"Ertesi gün yangın olan {int(comparison['Tiles'].iloc[0])} geliştirme karosu.")

    left, right = st.columns(2, gap="large")
    runs = [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(clean.RUNS.glob("*/result.json"))]
    with left:
        st.subheader("Model deneyleri (piksel Dice)")
        table = pd.DataFrame(runs).groupby("Name", as_index=False).agg(
            Dice=("Dice", "mean"), Seed=("Seed", "count")).sort_values("Dice")
        figure = go.Figure(go.Bar(
            y=table["Name"].map(experiment_label), x=table["Dice"] * 100, orientation="h", marker_color=BLUE,
            text=(table["Dice"] * 100).round(1), textposition="outside", customdata=table["Seed"],
            hovertemplate="%{y}: %{x:.1f} (%{customdata} seed)<extra></extra>"))
        figure.update_xaxes(range=[0, 52], gridcolor=GRID)
        figure.update_layout(height=300, plot_bgcolor="white", barcornerradius=4,
                             margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(figure, width="stretch")
        st.caption(f"Bugünkü yangını kopyalayan basit yöntem: {100 * runs[0]['PersistenceDice']:.1f}. "
                   "Her çubuk, o deneyde eğitilen seed'lerin ortalamasıdır.")
    with right:
        st.subheader("Eğitim seyri (seed 42)")
        history = pd.read_csv(clean.RUNS / f"{NAME}_seed42" / "history.csv")
        for column, title, color in (("StopDice", "Kontrol kümesi Dice", BLUE),
                                     ("TrainLoss", "Eğitim kaybı", ORANGE)):
            figure = go.Figure(go.Scatter(x=history["Epoch"], y=history[column], mode="lines",
                                          line=dict(color=color, width=2)))
            figure.update_xaxes(title="Epoch", gridcolor=GRID)
            figure.update_yaxes(gridcolor=GRID)
            figure.update_layout(height=170, plot_bgcolor="white", margin=dict(l=0, r=0, t=28, b=0),
                                 title=dict(text=title, font=dict(size=13)))
            st.plotly_chart(figure, width="stretch")


def main():
    st.set_page_config(page_title="FIRECOMMANDER", page_icon="🔥", layout="wide")
    st.title("🔥 FIRECOMMANDER")
    st.caption("Yarın yangın nereye yayılacak ve ekipler nereye gitmeli? "
               "(NDWS uydu verisi, 64×64 km karolar)")
    if not (RESULTS / "calibration.npz").exists():
        st.error("Sonuç dosyaları yok. Önce `python src/41_allocation.py` çalıştırın.")
        st.stop()
    tiles, size, _, comparison = load_index()
    tile, total, reveal = scenario_picker(tiles, size)
    raw, probability, truth, valid = load_tile(tile)
    operation, layers, performance = st.tabs(["Operasyon", "Veri katmanları", "Model başarısı"])
    with operation:
        operation_tab(raw, probability, truth, valid, total, reveal)
    with layers:
        layers_tab(raw)
    with performance:
        performance_tab(comparison)


main()
