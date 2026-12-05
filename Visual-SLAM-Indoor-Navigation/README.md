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

## Day 1 dataset preview
With the dataset and project dependencies available, run this from the repository root in PowerShell:
```powershell
python -m src.data.verify_dataset_loading
```
The script selects the first sequence under `dataset/tum_rgbd/`, reports the number of valid RGB-D associations, and displays one RGB/depth pair. To select a sequence explicitly, pass its Windows path:
```powershell
python -m src.data.verify_dataset_loading "dataset\tum_rgbd\rgbd_dataset_freiburg3_long_office_household"
```

## Day 2 ORB features
Run the complete ORB pipeline from the repository root. It processes associated RGB frames in timestamp order, one image at a time:
```powershell
python -m src.features.run_orb_pipeline
```
The script reports progress using the number of valid associated frames. It writes frame, consecutive-pair, and summary CSV files under `outputs/features/orb_day2/`. To save visualizations for selected one-based frame numbers and consecutive pairs, add options such as:
```powershell
python -m src.features.run_orb_pipeline --visualize-frames 1,10 --visualize-pairs 1-2,10-11 --show
```
The selected windows are shown one at a time; close each window to continue. Omit `--show` to save the selected images without opening windows.

## Smoke test
```powershell
python -m src.main
```
After backend modules are tested, run the dashboard:
```powershell
streamlit run frontend/app.py
```
