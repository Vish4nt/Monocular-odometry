# Monocular-odometry
A Monocular Visual Odometry (VO) pipeline implemented in [Python] used to estimate trajectory and camera pose using the Malaga Urban Dataset 2009.

This repository implements a Monocular Visual Odometry (VO) pipeline in Python using OpenCV to estimate the trajectory of a vehicle from the Malaga Urban Dataset 2009 (Extract 09). The system reconstructs the vehicle's path by tracking features across temporal frames and recovering pose information, using ground truth GPS data to solve monocular scale ambiguity.

Technical Approach
The pipeline follows a feature-based VO architecture with specific optimizations for drift reduction and robustness:
  1. Grid-Based Feature Detection (Shi-Tomasi)
      Technique: Shi-Tomasi Corner Detection (cv2.goodFeaturesToTrack).

      Optimization: The image is split into a 4x4 grid, with feature detection run independently on each tile.

      Why: This ensures keypoints are distributed evenly across the entire image, preventing features from clustering in a single high-contrast area (e.g., a tree or building). This spatial diversity               significantly improves the stability of the Essential Matrix calculation.

  2. Feature Tracking (KLT Optical Flow)

      Technique:Lucas-Kanade Optical Flow with Pyramids (cv2.calcOpticalFlowPyrLK).

      Logic: Tracks keypoints from frame $I_{t-1}$ to $I_t$.

      Maintenance: A minimum of 2000 features is maintained. If the count drops below this threshold, the detector is re-triggered on the current frame to replenish trackable points.

  3. Pose Estimation & Mathematics

      Essential Matrix ($E$): Computed using Nistér’s 5-Point Algorithm with RANSAC outlier rejection ($p=0.999$, threshold=1.0).
           Equation: The system solves for $E$ such that for normalized point correspondences $x_1, x_2$:$$x_2^T E x_1 = 0$$

      Decomposition: The rotation $R$ and translation $t$ are recovered from $E$ via Singular Value Decomposition (SVD).

      Coordinate Correction: The code explicitly handles the transformation from "Camera Frame" to "World Frame". The rotation update uses the transpose $R^T$ to correctly map camera motion to world              motion, fixing common "inverted turn" artifacts.

  4. Scale Recovery (Ground Truth)

      Rotation Sanity Check: If the calculated rotation between consecutive frames exceeds 0.2 radians (~11°), it is flagged as an artifact and ignored, preventing the trajectory from spiraling out of            control due to noisy data.

      Stationary Check: Pose updates are skipped if the calculated movement is negligible (< 10cm), effectively acting as a "parking brake" to prevent drift when the vehicle is stopped.
       
