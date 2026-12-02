# Copilot prompts — use one at a time

## General context
You are helping implement a beginner-level Python RGB-D indoor mapping and navigation project. Follow the repository structure. Use type hints, docstrings, pathlib, small testable functions, and clear errors. Do not invent camera intrinsics, depth scale, timestamp associations, poses, or accuracy values. Explain assumptions and add tests. Keep algorithms in `src/`; the Streamlit frontend must call backend functions.

## Day 1: dataset loader
Implement `src/data/dataset_loader.py`. Parse TUM-style `rgb.txt` and `depth.txt`, ignore blank/comment lines, resolve paths relative to the sequence directory, associate nearest timestamps within a configurable tolerance, and return records containing timestamps and paths. Validate missing files and empty associations. Add synthetic unit tests. Do not assume sequential filenames.

## Day 2: ORB features
Implement preprocessing and ORB detection/matching in `src/features/`. Convert RGB to grayscale, detect keypoints/descriptors, match with Hamming distance and a ratio test, visualize good matches, handle missing descriptors and too few matches. Add tests.

## Day 3: RGB-D PnP/RANSAC
Implement RGB-D 2D-to-3D correspondence creation and `solvePnPRansac` in `src/slam/pose_estimation.py`. Read intrinsics/depth scale from config, reject invalid depth, document units and transform direction, return explicit failure when matches/inliers are insufficient. Never fabricate poses or silently substitute ground truth.

## Day 4: point cloud
Implement depth back-projection and world-frame transformation in `src/mapping/pointcloud.py`. Use verified intrinsics and depth scale. Document camera-to-world/world-to-camera convention. Support explicit pose-source labels (`estimated` or `ground_truth`). Add synthetic tests and PLY export.

## Day 5: occupancy grid and A*
Implement `src/mapping/occupancy_grid.py` and `src/navigation/astar.py`. Define grid origin/resolution and occupied/free/unknown semantics, bounds, obstacle inflation, and diagonal corner-cutting rules. A* must reject invalid or blocked start/goal. Test reachable and unreachable maps. Do not treat unknown as free without an explicit policy.

## Day 6: Streamlit
Implement `frontend/app.py` with dataset selection, RGB/depth previews, buttons to run tested backend steps, and visualizations of saved results. Keep calculations in `src/`. Handle missing data/config. Do not assume a native Open3D window can be embedded in Streamlit; use exported images or a compatible viewer.

## Day 7: evaluation
Add trajectory evaluation only after timestamp association and coordinate-frame alignment are correct. Report frame counts, valid depth, feature matches/inliers, pose source, mapping settings, and path status. Never fabricate accuracy metrics.
