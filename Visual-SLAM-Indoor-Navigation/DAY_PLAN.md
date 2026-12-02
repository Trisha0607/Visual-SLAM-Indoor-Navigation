# Seven-day plan (about 2–3 hours/day)

**Day 1 — Setup and dataset:** Python environment, download/extract one complete RGB-D sequence, inspect timestamps/intrinsics/depth scale, implement loader. Output: paired RGB/depth previews.

**Day 2 — Features:** preprocessing, ORB keypoints, descriptor matching, ratio test, save match visualization. Output: feature and match images.

**Day 3 — Pose:** create RGB-D 2D–3D correspondences, estimate relative pose with PnP + RANSAC, document transform convention, compare with ground truth if available. Output: pose estimates/trajectory. If this fails, clearly separate a ground-truth-assisted mapping demo from estimated SLAM.

**Day 4 — 3D mapping:** back-project depth to 3D, transform points with camera poses, combine a short sequence, visualize/export PLY. Output: point cloud labelled by pose source.

**Day 5 — Navigation:** create 2D occupancy grid, define occupied/free/unknown cells, implement/test A*. Unknown space must not silently be treated as safe free space. Output: grid and valid path.

**Day 6 — Integration and Streamlit:** connect tested backend functions, build a simple dashboard to preview frames and show saved outputs. Output: working dashboard.

**Day 7 — Evaluation/demo:** test, calculate trajectory error only when alignment and ground truth are valid, document map/path limitations, capture screenshots, update README. Output: reproducible demo.

This is ambitious for one week. Prioritize a correct small end-to-end prototype over advanced features.
