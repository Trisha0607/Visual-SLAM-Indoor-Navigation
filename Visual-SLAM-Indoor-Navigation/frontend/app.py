"""Streamlit shell; connect backend functions after they are tested."""
import streamlit as st

st.set_page_config(page_title="Visual SLAM Indoor Navigation", layout="wide")
st.title("Visual SLAM-Based Indoor Mapping and Navigation")
st.info("Backend-first starter dashboard. Features will be connected after backend tests pass.")
st.write("RGB-D input → features → camera pose → 3D map → occupancy grid → A* path")
