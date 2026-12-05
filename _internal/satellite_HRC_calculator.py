import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

SIGMA = 5.670374419e-8  # Stefan-Boltzmann constant [W/(m² K⁴)]

st.set_page_config(page_title="Satellite Radiator Heat Rejection", layout="wide")
st.title("Satellite Radiator Heat Rejection Calculator")
st.caption("Constant radiator temperature | Incident external heat fluxes | Simple geometry")

st.markdown("""
Upload a CSV time history or use the example dataset. Fluxes are defined at the
radiator surface in W/m². The internal heat load is treated as heat already
delivered to the radiator; albedo and Earth IR are incident radiation.
""")

with st.sidebar:
    st.header("Radiator parameters")
    area = st.number_input("Radiator area [m²]", min_value=0.000001, value=1.0, step=0.1, format="%.4f")
    temperature = st.number_input("Radiator temperature [K]", min_value=1.0, value=273.15, step=1.0, format="%.2f")
    emissivity = st.number_input("IR emissivity, ε [-]", min_value=0.0, max_value=1.0, value=0.85, step=0.01)
    alpha_solar = st.number_input("Solar absorptivity, αs [-]", min_value=0.0, max_value=1.0, value=0.20, step=0.01)
    st.caption("Assumption: IR absorptivity = IR emissivity (Kirchhoff approximation).")

    st.header("Geometry assumptions")
    st.write("Space view factor = 1.0")
    st.write("Earth view factor is not applied separately.")
    st.write("Incident fluxes are already resolved onto the radiator surface.")

example = pd.DataFrame({
    "time_s": [0, 600, 1200, 1800, 2400, 3000],
    "internal_flux_W_m2": [50, 55, 65, 70, 60, 50],
    "albedo_flux_W_m2": [100, 120, 150, 130, 90, 70],
    "earth_ir_flux_W_m2": [220, 220, 225, 225, 220, 220],
})

uploaded = st.file_uploader("Upload time-history CSV", type=["csv"])
if uploaded is not None:
    try:
        data = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        st.stop()
else:
    data = example.copy()
    st.info("No file uploaded: example data is being used.")

required = ["time_s", "internal_flux_W_m2", "albedo_flux_W_m2", "earth_ir_flux_W_m2"]
missing = [c for c in required if c not in data.columns]
if missing:
    st.error("Missing required CSV column(s): " + ", ".join(missing))
    st.markdown("Required columns: `" + "`, `".join(required) + "`")
    st.stop()

data = data[required].copy()
for col in required:
    data[col] = pd.to_numeric(data[col], errors="coerce")

if data.isna().any().any():
    st.error("The input contains empty or non-numeric values. Check the CSV.")
    st.stop()

data = data.sort_values("time_s").reset_index(drop=True)
if len(data) < 2:
    st.error("At least two time points are required.")
    st.stop()
if (data["time_s"].diff().dropna() <= 0).any():
    st.error("Time values must be unique and strictly increasing.")
    st.stop()
if (data[["internal_flux_W_m2", "albedo_flux_W_m2", "earth_ir_flux_W_m2"]] < 0).any().any():
    st.error("Heat flux inputs must be non-negative.")
    st.stop()

# Constant-temperature emitted heat rejection.
emitted_flux = emissivity * SIGMA * temperature**4
data["emitted_power_W"] = emitted_flux * area
data["internal_load_W"] = data["internal_flux_W_m2"] * area
data["albedo_absorbed_W"] = alpha_solar * data["albedo_flux_W_m2"] * area
data["earth_ir_absorbed_W"] = emissivity * data["earth_ir_flux_W_m2"] * area
data["total_incoming_W"] = (
    data["internal_load_W"] +
    data["albedo_absorbed_W"] +
    data["earth_ir_absorbed_W"]
)
data["net_heat_rejection_W"] = data["emitted_power_W"] - data["total_incoming_W"]

# Integrate net heat rejection over time. Positive and negative portions are
# integrated separately so the user can distinguish rejection from heat deficit.
t = data["time_s"].to_numpy(dtype=float)
qnet = data["net_heat_rejection_W"].to_numpy(dtype=float)
positive = np.maximum(qnet, 0.0)
negative_magnitude = np.maximum(-qnet, 0.0)
positive_energy_J = float(np.trapezoid(positive, t))
negative_energy_J = float(np.trapezoid(negative_magnitude, t))
net_energy_J = float(np.trapezoid(qnet, t))

st.subheader("Input time history")
st.dataframe(data[required], use_container_width=True, hide_index=True)

st.subheader("Results")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Radiated power", f"{emitted_flux * area:,.2f} W")
c2.metric("Maximum net rejection", f"{data['net_heat_rejection_W'].max():,.2f} W")
c3.metric("Minimum net rejection", f"{data['net_heat_rejection_W'].min():,.2f} W")
c4.metric("Average net rejection", f"{data['net_heat_rejection_W'].mean():,.2f} W")

e1, e2, e3 = st.columns(3)
e1.metric("Positive rejected energy", f"{positive_energy_J / 1000:,.2f} kJ")
e2.metric("Negative-balance energy", f"{negative_energy_J / 1000:,.2f} kJ")
e3.metric("Net integrated energy", f"{net_energy_J / 1000:,.2f} kJ")

if (data["net_heat_rejection_W"] < 0).any():
    st.warning("Net heat rejection is negative at one or more time points. At the specified constant temperature, incoming heat exceeds emitted heat during those periods.")
else:
    st.success("Net heat rejection is non-negative at all supplied time points.")

st.subheader("Time-history plots")
plot_df = data[["time_s", "emitted_power_W", "total_incoming_W", "net_heat_rejection_W"]].melt(
    id_vars="time_s", var_name="quantity", value_name="power_W"
)
fig = px.line(plot_df, x="time_s", y="power_W", color="quantity",
              labels={"time_s": "Time [s]", "power_W": "Power [W]", "quantity": "Quantity"})
fig.add_hline(y=0, line_dash="dash", line_color="gray")
st.plotly_chart(fig, use_container_width=True)

load_df = data[["time_s", "internal_load_W", "albedo_absorbed_W", "earth_ir_absorbed_W"]].melt(
    id_vars="time_s", var_name="heat_load", value_name="power_W"
)
fig_load = px.line(load_df, x="time_s", y="power_W", color="heat_load",
                   labels={"time_s": "Time [s]", "power_W": "Absorbed/delivered load [W]", "heat_load": "Heat-load component"})
st.plotly_chart(fig_load, use_container_width=True)

st.subheader("Detailed calculation table")
st.dataframe(data, use_container_width=True, hide_index=True)

csv_bytes = data.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download results as CSV",
    data=csv_bytes,
    file_name="radiator_heat_rejection_results.csv",
    mime="C:/Users/yunus/Desktop/python_Code_folder/csv"
)

st.caption(
    "Model limitations: no radiator thermal capacitance, no temperature response, "
    "no direct solar term, no conduction/contact network, no view-factor calculation, "
    "and no distinction between front/back surfaces. Results are a heat-rejection "
    "margin at the user-prescribed constant temperature, not a transient thermal solution."
)
