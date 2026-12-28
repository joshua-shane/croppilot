"""CropPilot Streamlit app — immersive, reactive advisory experience.

Run: streamlit run src/app/streamlit_app.py

UX principles used:
- Direct manipulation: every slider recomputes instantly (no submit button).
- Progressive disclosure: results live in tabs, headline first.
- Presets: one-click realistic farm profiles to explore behaviour.
- Visual encoding: donut for probabilities, coloured bars for SHAP impacts.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.models.chain import CropAdvisor, FarmInputs

st.set_page_config(
    page_title="CropPilot", page_icon="🌱", layout="wide", initial_sidebar_state="expanded"
)

CROP_EMOJI = {
    "rice": "🌾",
    "jute": "🪢",
    "cotton": "☁️",
    "coffee": "☕",
    "maize": "🌽",
    "banana": "🍌",
    "mango": "🥭",
    "grapes": "🍇",
    "watermelon": "🍉",
    "muskmelon": "🍈",
    "apple": "🍎",
    "orange": "🍊",
    "papaya": "🥠",
    "coconut": "🥥",
    "chickpea": "🫘",
    "kidneybeans": "🫘",
    "mothbeans": "🫘",
    "mungbean": "🫘",
    "blackgram": "🫘",
    "lentil": "🫘",
    "pomegranate": "🍎",
    "castort seed": "🌿",
    "pigeonpeas": "🫛",
}

PRESETS = {
    "KERALA": {
        "n": 90,
        "p": 42,
        "k": 40,
        "ph": 6.6,
        "temperature": 24.0,
        "humidity": 82.0,
        "rainfall": 210.0,
        "state": "kerala",
        "season": "kharif",
    },
    "RAJASTHAN": {
        "n": 20,
        "p": 60,
        "k": 20,
        "ph": 7.9,
        "temperature": 30.0,
        "humidity": 40.0,
        "rainfall": 120.0,
        "state": "rajasthan",
        "season": "rabi",
    },
    "NILGIRI": {
        "n": 100,
        "p": 20,
        "k": 10,
        "ph": 5.8,
        "temperature": 18.0,
        "humidity": 75.0,
        "rainfall": 150.0,
        "state": "tamil nadu",
        "season": "whole year",
    },
    "PUNJAB": {
        "n": 120,
        "p": 45,
        "k": 40,
        "ph": 7.2,
        "temperature": 26.0,
        "humidity": 55.0,
        "rainfall": 90.0,
        "state": "punjab",
        "season": "rabi",
    },
}
PRESET_LABELS = {
    "KERALA": "🌊 Kerala paddy belt",
    "RAJASTHAN": "🏜️ Arid Rajasthan",
    "NILGIRI": "🌄 Nilgiri plateau",
    "PUNJAB": "🌽 Punjab breadbasket",
}

SEASONS = ["kharif", "rabi", "whole year", "summer", "autumn", "winter", "spring"]


@st.cache_resource
def advisor() -> CropAdvisor:
    return CropAdvisor()


def _css() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.4rem;}
        div[data-testid="stMetric"] {
            background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
            border: 1px solid #bbf7d0; border-radius: 14px; padding: 14px 18px;
        }
        div[data-testid="stMetricLabel"] {color:#166534;}
        .crop-hero {
            background: linear-gradient(135deg, #14532d 0%, #16a34a 100%);
            color: white; padding: 22px 28px; border-radius: 18px; margin-bottom: 14px;
        }
        .crop-hero .big {font-size: 2.4rem; font-weight: 800; letter-spacing: .5px;}
        .crop-hero .sub {opacity: .85; font-size: 1rem;}
        .tag {background:#ecfdf5; color:#047857; border:1px solid #a7f3d0;
              border-radius: 999px; padding: 3px 14px; font-weight: 600;}
        footer {visibility: hidden;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _donut(df: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(df)
        .mark_arc(innerRadius=62, cornerRadius=6, padAngle=0.02)
        .encode(
            theta=alt.Theta(field="probability", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                field="crop",
                scale=alt.Scale(range=["#16a34a", "#86efac", "#bbf7d0"]),
                legend=alt.Legend(title=None),
            ),
            tooltip=["crop", alt.Tooltip("probability:Q", format=".1%")],
        )
        .properties(height=260, title="Confidence mix")
    )


def _shap_bars(items: list[dict]) -> alt.Chart:
    df = pd.DataFrame(items)
    df["abs"] = df["impact"].abs()
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("impact:Q", title="SHAP impact (log-odds)"),
            y=alt.Y(
                "feature:N",
                sort="-x",
                title=None,
                axis=alt.Axis(labelExpr="replace(datum.label,'num__','')"),
            ),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(domain=["supports", "against"], range=["#16a34a", "#dc2626"]),
                legend=alt.Legend(title=None),
            ),
            tooltip=["feature", "value", "impact", "direction"],
        )
        .properties(height=250, title="What drove the recommendation")
    )


def main() -> None:
    """Reactive advisory page: inputs recompute the whole dashboard live."""
    _css()
    st.markdown("## 🌱 CropPilot")
    st.caption(
        "Live crop & yield decision support — move any slider and everything updates. "
        "Advisory only; validate with your local agriculture office."
    )

    with st.sidebar:
        st.header("⚡ Quick profiles")
        codes = ["CUSTOM"] + list(PRESETS)
        chosen = st.radio(
            "Preset",
            codes,
            format_func=lambda c: PRESET_LABELS.get(c, "— custom —"),
            label_visibility="collapsed",
        )
        base = PRESETS.get(chosen, {})
        st.header("🧪 Soil")
        n = st.slider("Nitrogen (N, kg/ha)", 0.0, 150.0, float(base.get("n", 90.0)))
        p = st.slider("Phosphorus (P, kg/ha)", 0.0, 150.0, float(base.get("p", 42.0)))
        k = st.slider("Potassium (K, kg/ha)", 0.0, 200.0, float(base.get("k", 40.0)))
        ph = st.slider("pH", 3.0, 10.0, float(base.get("ph", 6.6)))
        st.header("🌦️ Weather")
        temperature = st.slider("Temperature (°C)", 0.0, 50.0, float(base.get("temperature", 24.0)))
        humidity = st.slider("Humidity (%)", 0.0, 100.0, float(base.get("humidity", 82.0)))
        rainfall = st.slider("Rainfall (mm)", 0.0, 3000.0, float(base.get("rainfall", 210.0)))
        st.header("🚜 Farm")
        area = st.number_input("Area (hectares)", 0.1, 10_000.0, 2.5, 0.1)
        state = st.text_input("State", base.get("state", "kerala")).lower()
        season = st.selectbox("Season", SEASONS, index=SEASONS.index(base.get("season", "kharif")))

    inputs = FarmInputs(
        n=n,
        p=p,
        k=k,
        ph=ph,
        temperature=temperature,
        humidity=humidity,
        rainfall=rainfall,
        area_ha=float(area),
        state=state,
        season=season,
    )

    with st.spinner("Consulting the models…"):
        result = advisor().advise(inputs)

    best = result["chosen_crop"]
    if st.session_state.get("last_crop") != best:
        st.toast(f"🌱 Now recommending: {best.title()}")
        st.session_state.last_crop = best

    prob_df = pd.DataFrame(result["recommended_crops"])
    hero, donut = st.columns([2, 1])
    with hero:
        st.markdown(
            f"""<div class="crop-hero">
            <div class="big">{CROP_EMOJI.get(best, "🌱")} {best.title()}</div>
            <div class="sub">{prob_df.iloc[0]["probability"]:.0%} model confidence ·
            {result["yield"]["yield_t_per_ha"]} t/ha expected ·
            {result["harvest"]["tonnes"]} t total on {area} ha</div></div>""",
            unsafe_allow_html=True,
        )
        alts = " &nbsp; ".join(
            f"<span class='tag'>{CROP_EMOJI.get(c['crop'], '🌱')} "
            f"{c['crop'].title()} {c['probability']:.0%}</span>"
            for c in result["recommended_crops"][1:]
        )
        if alts:
            st.markdown(f"**Also viable:** &nbsp;{alts}", unsafe_allow_html=True)
    with donut:
        st.altair_chart(_donut(prob_df), use_container_width=True)

    tab_yield, tab_fert, tab_why = st.tabs(
        ["📈 Yield & harvest", "🧪 Fertilizer", "🧠 Why this crop?"]
    )

    with tab_yield:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Yield",
            f"{result['yield']['yield_t_per_ha']} t/ha",
            help=f"method: {result['yield']['method']}",
        )
        m2.metric("Tonnes", f"{result['harvest']['tonnes']} t")
        m3.metric("Quintals", f"{result['harvest']['quintals']}")
        m4.metric("Kilograms", f"{result['harvest']['kg']:,.0f} kg")
        if result["yield"]["method"] == "regional_median":
            st.info(
                "The yield dataset covers major field crops; for this crop we show the "
                f"**median for {state}/{season}** — treat it as a rough planning figure."
            )
        comp = advisor()
        rows = []
        for c in result["recommended_crops"]:
            y = comp.predict_yield(c["crop"], inputs)
            rows.append({"crop": c["crop"], "t/ha": y["yield_t_per_ha"], "method": y["method"]})
        cmp_df = pd.DataFrame(rows)
        chart = (
            alt.Chart(cmp_df)
            .mark_bar(cornerRadiusEnd=6)
            .encode(
                x=alt.X("crop:N", title=None, axis=alt.Axis(labelAngle=0, labelExpr="datum.label")),
                y=alt.Y("t/ha:Q", title="expected yield (t/ha)"),
                color=alt.Color(
                    "method:N",
                    scale=alt.Scale(range=["#16a34a", "#94a3b8"]),
                    legend=alt.Legend(title=None),
                ),
                tooltip=["crop", "t/ha", "method"],
            )
            .properties(height=240, title="Yield across your top options")
        )
        st.altair_chart(chart, use_container_width=True)

    with tab_fert:
        f = result["fertilizer"]
        if f:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Nitrogen", f"{f['N_kg_ha']:.0f} kg/ha")
            c2.metric("Phosphorus", f"{f['P_kg_ha']:.0f} kg/ha")
            c3.metric("Potassium", f"{f['K_kg_ha']:.0f} kg/ha")
            c4.metric("Target pH", f"{f['target_pH']}")
            need_n = max(0.0, f["N_kg_ha"] - n)
            st.progress(
                min(1.0, n / max(f["N_kg_ha"], 1e-9)),
                text=f"Soil N vs target: your {n:.0f} of {f['N_kg_ha']:.0f} kg/ha"
                + (f" — top-dress ≈ {need_n:.0f} kg/ha" if need_n > 1 else " — already sufficient"),
            )
            st.caption(
                "Baselines from Fertilizer.csv; split applications & local soil tests still rule."
            )
        else:
            st.warning("No fertilizer table entry for this crop in the public dataset.")

    with tab_why:
        if result["explanation"]:
            st.altair_chart(_shap_bars(result["explanation"]), use_container_width=True)
            st.caption(
                "TreeSHAP contributions toward the recommended class (log-odds). "
                "Green supports, red against."
            )
        else:
            st.info("No explanation artifacts available.")


if __name__ == "__main__":
    main()
