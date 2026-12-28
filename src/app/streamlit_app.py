"""CropPilot Streamlit app: soil/weather form -> top-3 crops, yield, harvest.

Run: streamlit run src/app/streamlit_app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.models.chain import CropAdvisor, FarmInputs


@st.cache_resource
def advisor() -> CropAdvisor:
    return CropAdvisor()


def main() -> None:
    """Single-page advisory UI."""
    st.set_page_config(page_title="CropPilot", page_icon="🌱", layout="wide")
    st.title("🌱 CropPilot — crop recommendation & yield prediction")
    st.caption(
        "Synthetic-free public Kaggle data · play advisory only — validate locally before sowing."
    )

    with st.sidebar:
        st.header("Farm inputs")
        n = st.slider("Nitrogen (N, kg/ha)", 0.0, 150.0, 90.0)
        p = st.slider("Phosphorus (P, kg/ha)", 0.0, 150.0, 42.0)
        k = st.slider("Potassium (K, kg/ha)", 0.0, 200.0, 40.0)
        ph = st.slider("pH", 3.0, 10.0, 6.6)
        temperature = st.slider("Temperature (°C)", 0.0, 50.0, 24.0)
        humidity = st.slider("Humidity (%)", 0.0, 100.0, 82.0)
        rainfall = st.slider("Rainfall (mm)", 0.0, 3000.0, 210.0)
        area = st.number_input("Farm area (hectares)", 0.1, 10_000.0, 2.5)
        state = st.text_input("State", "kerala").lower()
        season = st.selectbox(
            "Season", ["kharif", "rabi", "whole year", "summer", "autumn", "winter", "spring"]
        )
        go = st.button("Advise", type="primary")

    if not go:
        st.info("Set your soil & weather values, then press **Advise**.")
        return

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
    result = advisor().advise(inputs)

    c1, c2, c3 = st.columns(3)
    c1.metric("Recommended crop", result["chosen_crop"].title())
    c2.metric(
        "Expected yield",
        f"{result['yield']['yield_t_per_ha']} t/ha",
        help=f"method: {result['yield']['method']}",
    )
    c3.metric(
        "Total harvest",
        f"{result['harvest']['tonnes']} t",
        f"= {result['harvest']['quintals']} quintals = {result['harvest']['kg']:,.0f} kg",
    )

    st.subheader("Top crop options")
    probs = pd.DataFrame(result["recommended_crops"])
    st.bar_chart(probs.set_index("crop")["probability"])

    st.subheader("Why these crops? (SHAP top features)")
    for item in result["explanation"]:
        line = (
            f"- **{item['feature']}** = {item['value']:.2f} "
            f"→ {item['impact']:+.3f} ({item['direction']})"
        )
        st.markdown(line)

    if result["fertilizer"]:
        st.subheader("Fertilizer guidance")
        f = result["fertilizer"]
        st.table(
            pd.DataFrame([f]).rename(
                columns={
                    "N_kg_ha": "N (kg/ha)",
                    "P_kg_ha": "P (kg/ha)",
                    "K_kg_ha": "K (kg/ha)",
                    "target_pH": "target pH",
                }
            )
        )
    else:
        st.warning("No fertilizer table entry for this crop in the public dataset.")

    if result["yield"]["method"] == "regional_median":
        st.info(
            "The yield model's dataset does not cover this crop; showing the median "
            f"yield for {state}/{season} instead — treat as a rough estimate."
        )


if __name__ == "__main__":
    main()
