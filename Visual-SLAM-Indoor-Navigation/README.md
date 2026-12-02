# Visual SLAM-Based Indoor Mapping and Navigation

Starter skeleton for a software-only RGB-D indoor mapping and A* navigation mini-project.

## Pipeline
RGB-D dataset -> timestamp association -> ORB features/matching -> RGB-D PnP/RANSAC pose estimation -> 3D point-cloud integration -> 2D occupancy grid -> A*.

This is a starter repository, not a finished SLAM system. If dataset ground-truth poses are used to align point clouds, label that experiment as ground-truth-assisted mapping, not independently estimated SLAM. Do not invent accuracy figures.

## Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Download the complete TUM RGB-D sequence separately and extract it under:
`dataset/tum_rgbd/rgbd_dataset_freiburg1_desk/`
Do not commit the dataset images/archive to GitHub. Verify the exact sequence intrinsics, depth encoding/scale, and timestamp files before processing.

## Smoke test
```powershell
python -m src.main
```
After backend modules are tested, run the dashboard:
```powershell
streamlit run frontend/app.py
```
