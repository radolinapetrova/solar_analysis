import datetime
import json

import streamlit as st
import folium
from streamlit_folium import st_folium
import geopandas as gpd
from shapely.geometry import box
from streamlit_modal import Modal
from pyogrio import read_dataframe
from pathlib import Path
from zoneinfo import ZoneInfo
from sent import download_s2_month, search_s2_month

# -------------------- CONFIG --------------------
gpkg_path = "wijkenbuurten_2024_v1.gpkg"
municipalities_layer = "gemeenten" # name of the layer with municipalities
municipality_name  = "gemeentenaam" # column with municipality names
municipality_code  = "gemeentecode" # column with municipality codes
nl_geojson = "nl_geometry.geojson"


# PAGE LAYOUT
st.set_page_config(layout="wide")
st.markdown("<h1 style='text-align: center;'>Solar Analysis</h1>", unsafe_allow_html=True)
# ANALYSIS MODAL
modal = Modal(key="analysis_modal", title="Analysis Details", max_width="750px")

# DATA 
# Loading and caching the municipalities
@st.cache_data(show_spinner=False)
def load_municipalities(gpkg_path: str, layer: str, name_col: str, code_col: str):
    # Making a geo dataframe only with the name, code, and coordinates of the municipalities
    gdf_28992 = read_dataframe(gpkg_path, layer=layer)[[name_col, code_col, "geometry"]].copy()
    
    # Making a geo data frame with crs because folium requires
    gdf_4326 = gdf_28992.to_crs(4326)
    gdf_4326[code_col] = gdf_4326[code_col].astype(str) # Making sure the codes are strings
    # Making sure there are no duplicates
    if not gdf_4326[code_col].is_unique:
        gdf_4326 = gdf_4326.dissolve(by=code_col, aggfunc={name_col: "first"}, as_index=False)
    gdf_4326["geometry"] = gdf_4326.geometry.simplify(0.0007, preserve_topology=True) # Simplifying the polygons so not all little derails are shown

    # Making a geo dataframe with the codes and names of the municipalities
    attributes = gdf_4326.drop(columns="geometry").copy() # !!! order schouldn't be changed

    # Making a geojson with the municipalities for Folium and a parsed dict for 
    munic_json = gdf_4326.to_json()
    municipalities_dict = json.loads(munic_json) # !!! order shouldn't be changed
    # Enumerating the municipality codes in their original order for easier details fetching
    muni_index = {code: i for i, code in enumerate(gdf_4326[code_col].tolist())}

    return gdf_28992, attributes, munic_json, municipalities_dict, muni_index

gdf_28992, attributes, municipalities_json, municipalities, municipalities_index = load_municipalities(gpkg_path, municipalities_layer, municipality_name, municipality_code)

# Saving the user input in a dictionary that persist across reruns
st.session_state.setdefault("analysis_info", None) 
st.session_state.setdefault("selected_municipality", None) 

# LAYOUT
col1, col2 = st.columns([1, 3])

# LEFT PANEL (USER INPUT)
with col1:

    # Selection of the municipality
    st.subheader("Select Municipality")
    # Sorting the dictionary with mun. names and codes in alphabetical order 
    opts = attributes.sort_values(municipality_name).to_dict("records")
    # Saving the selected municipality name and code
    selected_muni = st.selectbox(
        "Municipality (code – name)",
        opts,
        format_func=lambda r: f"{r[municipality_code]} – {r[municipality_name]}",
        key="select_muni"
    )
    # Saving the data from being lost with rerendering
    st.session_state["selected_municipality"] = {
        "code": selected_muni[municipality_code],
        "name": selected_muni[municipality_name],
    }

    # Placing the inputs in a form to prevent rerendering after every change
    with st.form("controls", clear_on_submit=False):
        st.subheader("Select a Week")
        # Assigning the selected date to a variable
        date = st.date_input(
            "Start date",
            value=datetime.datetime.now(ZoneInfo("Europe/Amsterdam")).date(),
            min_value=datetime.date(2020, 1, 1),
            max_value=datetime.datetime.now(ZoneInfo("Europe/Amsterdam")).date(),
            key="date"
        )

        # Making sure the date is Monday by substracting the number of the selected day from it
        start_date = date - datetime.timedelta(days=date.weekday())  
        # Making the end date Sunday (6 days later)
        end_date = start_date + datetime.timedelta(days=6)
        # Displaying the selected week
        st.write(f"Selected week: **{start_date.strftime('%d-%m-%Y')} to {end_date.strftime('%d-%m-%Y')}**")

        # Selection of the analysis type
        st.subheader("Select Type of Analysis")
        # Saving the type of the analysis in a variable
        analysis_type = st.selectbox(
            "Analysis type",
            [
                "Solar Radiation Analysis/Prediction", # (estimated) amount of solar irradiance reaching the ground
                "Solar Power Output Estimation", # potential power output in the area (estimation of how much electricity would be produced if solar panels are installed)
                "Terrain & Land Surface Suitability", # classification and identification of the terrain for evaluation of solar panel instalation suitability
            ],
            key="analysis_type"
        )

        # Button for creation of the analysis and submitting the 
        submitted = st.form_submit_button("Analyze Selected Municipality")

        # Saving the values whenever the analysis button is clicked
        if submitted:
            # Checking if everything is filled in
            if analysis_type and date:
                st.session_state.analysis_info = {
                    "municipality": selected_muni[municipality_name],
                    "code": selected_muni[municipality_code],
                    "start": start_date,
                    "end": end_date,
                    "analysis_type": analysis_type,
                }   


                modal.open()
                
            else:
                st.error("Please provide all required information before continuing")




# RIGHT PANEL (MAP)
with col2:
    # Creating the base map centered in the Netherlands
    m = folium.Map(location=[52.1, 5.3], zoom_start=7, tiles="Esri.WorldImagery")

    # Fading the area outside the Netherlands
    outer = box(-180, -90, 180, 90)
    
    # Adding municipalities border
    folium.GeoJson(
        municipalities_json,
        name="Municipalities",
        style_function=lambda _ : {"fillOpacity": 0.05, "weight": 1.5, "color": "#FFD54F"},
        interactive=False,
        zoom_on_click=False,
        control=False,
    ).add_to(m)

    # Retrieving the user input
    sel_info = st.session_state.get("selected_municipality")
    # highlighting the selected municipality
    if sel_info is not None:
        # Fetching the municipality code
        sel_code = sel_info["code"]
        # Getting the index of the selected municpality code
        selected_mun_index = municipalities_index.get(sel_code)
        if selected_mun_index is not None:
            feature = municipalities["features"][selected_mun_index] # getting the selected municipality by index

            # Passing the municipality data to the map
            folium.GeoJson(
                {"type": "FeatureCollection", "features": [feature]},
                name="Selected municipality",
                style_function=lambda _ : {"fillOpacity": 0.15, "weight": 4, "color": "#2962FF"},
                interactive=False,
            ).add_to(m)


    st_folium(m, width=750, height=550, key="map", returned_objects=[])

# MODAL
if modal.is_open():
    with modal.container():
        # Getting the user input
        info = st.session_state.analysis_info
        
        # Displaying appropriate messages
        if info["analysis_type"] == "Solar Radiation Analysis/Prediction":
            st.markdown("Analysis successful\n")
            # !!! for debugging 
            # Table with found items for s2
            table = st.session_state.get("s2_week_table")
            if table:
                st.markdown("**Sentinel-2 picks for this week**")
                st.dataframe(table, width=True)
            table2 = st.session_state.get("msg_week_table")
            if table2:
                st.markdown("**MSG picks for this week**")
                st.dataframe(table2, width=True)
                
        elif info["analysis_type"] == "Solar Power Output Estimation":
            st.write("Solar output estimation successful\n"
                     "This will be used to estimate the potential power output in the area. "
                     "*Estimation of how much electricity will be produced if solar panles are placed in the areas. ")
        elif info["analysis_type"] == "Terrain & Land Surface Suitability":
            st.write("Terrain & Land Surface Suitability Analysis. "
                     "This will be used classification and evaluation of the terrain for the suitability for installation of solar panels")
        else:
            st.warning("Unknown analysis type")

        if st.button("Close"):
            modal.close()

