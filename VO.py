# Feature detection with Grid-based shi tomasi detection
import numpy as np
import cv2
import os
import re

class MalagaVisualOdometry:
    def __init__(self, img_dir, pose_file_path):
        self.img_dir = img_dir
        self.pose_file_path = pose_file_path
        
        # ---------------------------------------------------------
        # 1. LOAD IMAGES
        # ---------------------------------------------------------
        if not os.path.exists(img_dir):
            raise ValueError(f"CRITICAL ERROR: Folder '{img_dir}' not found.")

        self.images = []
        all_files = os.listdir(img_dir)
        print(f"Scanning {len(all_files)} files...")

        for f in all_files:
            # STRICTLY filter for images
            if f.lower().endswith(('.jpg', '.png', '.jpeg')):
                # IGNORE Right camera images (Stereo creates artifacts in Monocular VO)
                if 'right' in f.lower(): 
                    continue
                
                # Check for timestamp in filename
                match = re.search(r"(\d+\.\d+)", f)
                if match:
                    self.images.append(f)

        self.images = sorted(self.images, key=lambda x: float(re.search(r"(\d+\.\d+)", x).group(1)))
        print(f"✅ Initialized with {len(self.images)} images (Left Camera Only).")

        # ---------------------------------------------------------
        # 2. SETUP
        # ---------------------------------------------------------
        self.ground_truth = self._load_pose_file(pose_file_path)
        
        # Malaga Rectified Cam Params
        self.focal = 822.0  
        self.pp = (512.0, 384.0) 
        
        # Robust LK Optical Flow Settings
        self.lk_params = dict(winSize=(31, 31), 
                              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

        self.id = 0
        self.n_features = 0
        
        # Initialize Pose
        self.R = np.eye(3)
        self.t = np.zeros((3, 1))
        
        # Trajectory History
        self.path_vo = []  
        self.path_gps = [] 

        self.process_first_frame()

    def detect_features(self, img):
        """
        GRID-BASED DETECTION
        Splits image into 4x4 tiles to ensure features are found 
        on both Left and Right sides (prevents drift).
        """
        n_rows = 4
        n_cols = 4
        # Target total features
        max_feats_total = 3000
        max_feats_per_tile = int(max_feats_total / (n_rows * n_cols))
        
        h, w = img.shape
        h_step = h // n_rows
        w_step = w // n_cols
        
        all_keypoints = []

        for r in range(n_rows):
            for c in range(n_cols):
                y1, y2 = r * h_step, (r + 1) * h_step
                x1, x2 = c * w_step, (c + 1) * w_step
                
                roi = img[y1:y2, x1:x2]
                
                # Shi-Tomasi Corner Detection (Better than FAST for tracking)
                pts = cv2.goodFeaturesToTrack(roi, maxCorners=max_feats_per_tile, 
                                              qualityLevel=0.01, minDistance=10)
                
                if pts is not None:
                    # Shift points back to global coordinates
                    pts += np.array([x1, y1], dtype=np.float32)
                    all_keypoints.append(pts)
        
        if not all_keypoints:
            return np.array([]).reshape(-1, 1, 2)
            
        return np.vstack(all_keypoints)

    def process_frame(self):
        # 1. Feature Maintenance
        if self.n_features < 2000:
            self.p0 = self.detect_features(self.old_frame)
            self.n_features = len(self.p0)

        # 2. Optical Flow
        self.p1, st, err = cv2.calcOpticalFlowPyrLK(self.old_frame, self.current_frame, self.p0, None, **self.lk_params)
        
        scale = 0.0
        # Default to previous rotation if we skip calculation
        R_new = np.eye(3) 
        t_new = np.zeros((3, 1))
        
        if self.p1 is not None:
            good_old = self.p0[st == 1]
            good_new = self.p1[st == 1]

            # 3. GET SCALE (Parking Brake Logic)
            scale = self.get_absolute_scale()
            
            # Only process pose if car moved > 10cm and we have enough points
            if len(good_new) > 10 and scale > 0.1:
                
                E, mask = cv2.findEssentialMat(good_new, good_old, self.focal, self.pp, cv2.RANSAC, 0.999, 1.0, None)
                _, R, t, _ = cv2.recoverPose(E, good_old, good_new, focal=self.focal, pp=self.pp)

                # 4. ROTATION SANITY CHECK
                # If rotation is > 10 degrees (0.2 rad) in one frame, it's a glitch. Ignore it.
                rot_vec, _ = cv2.Rodrigues(R)
                if np.linalg.norm(rot_vec) < 0.2:
                    R_new = R
                    t_new = t
                else:
                    # Ignore rotation, keep translation
                    t_new = t
            
            # 5. UPDATE POSE (The Direction Fix)
            if scale > 0.1:
                # Transpose R (R.T) converts "World Motion" to "Camera Motion"
                # This fixes the "Left Turn becomes Right Turn" bug.
                
                # Update Position: Old_Pos + Scale * (Rotation * Local_Move)
                self.t = self.t + scale * self.R.dot(t_new)
                
                # Update Rotation: Old_Rot * Local_Rot_Inverse
                self.R = self.R.dot(R_new.T) 

            # 6. Update History
            self.old_frame = self.current_frame.copy()
            self.p0 = good_new.reshape(-1, 1, 2)
            self.n_features = self.p0.shape[0]

        # 7. Save Paths
        self.path_vo.append((self.t[0,0], self.t[2,0]))
        gt = self.get_true_coordinates()
        self.path_gps.append((gt[0], gt[2]))

        self.id += 1
        if self.id < len(self.images):
            self.current_frame = cv2.imread(os.path.join(self.img_dir, self.images[self.id]), 0)

    # ----------------------------------------------------
    #  HELPERS
    # ----------------------------------------------------
    def _load_pose_file(self, path):
        gt = {}
        if not os.path.exists(path): return gt
        
        first_lat, first_lon = None, None
        with open(path, 'r') as f:
            for line in f:
                if line.startswith('%'): continue
                parts = line.strip().split()
                if len(parts) < 4: continue 
                try:
                    ts = float(parts[0])
                    lat, lon, alt = float(parts[1]), float(parts[2]), float(parts[3])
                    
                    if first_lat is None: 
                        first_lat, first_lon = lat, lon
                        x, y, z = 0, 0, 0
                    else:
                        # Convert Lat/Lon to Meters
                        d_lat = lat - first_lat
                        d_lon = lon - first_lon
                        z = d_lat * 111132.0 
                        x = d_lon * 111132.0 * np.cos(np.radians(lat))
                        y = alt 
                    gt[ts] = np.array([[x], [y], [z]])
                except ValueError: continue
        return gt

    def _get_timestamp(self, filename):
        return float(re.search(r"(\d+\.\d+)", filename).group(1))

    def _get_closest_ground_truth(self, timestamp):
        if not self.ground_truth: return np.zeros((3, 1))
        closest_ts = min(self.ground_truth.keys(), key=lambda k: abs(k - timestamp))
        return self.ground_truth[closest_ts]

    def process_first_frame(self):
        self.old_frame = cv2.imread(os.path.join(self.img_dir, self.images[0]), 0)
        self.current_frame = cv2.imread(os.path.join(self.img_dir, self.images[1]), 0)
        self.id = 1
        self.p0 = self.detect_features(self.old_frame)
        self.n_features = len(self.p0)

    def get_absolute_scale(self):
        if not self.ground_truth: return 1.0 
        prev_ts = self._get_timestamp(self.images[self.id - 1])
        curr_ts = self._get_timestamp(self.images[self.id])
        prev_pos = self._get_closest_ground_truth(prev_ts)
        curr_pos = self._get_closest_ground_truth(curr_ts)
        return np.linalg.norm(curr_pos - prev_pos)
    
    def get_true_coordinates(self):
        return self._get_closest_ground_truth(self._get_timestamp(self.images[self.id])).flatten()

    def has_next_frame(self):
        return self.id < len(self.images)

# ----------------------------------------------
# MAIN LOOP
# ----------------------------------------------
def main():
    # === PATHS ===
    img_path = r"D:\MTECH\Robotics Projects\malaga-urban-dataset-extract-09\Images"
    pose_path = r"D:\MTECH\Robotics Projects\malaga-urban-dataset-extract-09\malaga-urban-dataset_GPS.txt"
    
    try:
        vo = MalagaVisualOdometry(img_path, pose_path)
    except Exception as e:
        print(f"Error: {e}")
        return

    # Visualization
    start_x_gt, start_z_gt = None, None
    scale = 1.0
    offset_x, offset_y = 400, 400

    while vo.has_next_frame():
        vo.process_frame()
        
        traj = np.zeros((800, 800, 3), dtype=np.uint8)
        path_vo, path_gps = vo.path_vo, vo.path_gps
        
        if not path_gps: continue

        if start_x_gt is None: 
            start_x_gt, start_z_gt = path_gps[0][0], path_gps[0][1]

        # Draw Trajectory
        # Use step > 1 to speed up drawing if list gets long
        step = 1 if len(path_vo) < 5000 else 5
        
        for i in range(0, len(path_vo), step):
            # VO (Green)
            vx, vz = path_vo[i]
            draw_vx = int(vx * scale) + offset_x
            draw_vz = int(vz * scale) + offset_y
            
            # GPS (Red)
            gx, gz = path_gps[i]
            draw_gx = int((gx - start_x_gt) * scale) + offset_x
            draw_gz = int((gz - start_z_gt) * scale) + offset_y

            if 0 <= draw_vx < 800 and 0 <= draw_vz < 800: 
                traj[draw_vz, draw_vx] = (0, 255, 0)
            if 0 <= draw_gx < 800 and 0 <= draw_gz < 800: 
                traj[draw_gz, draw_gx] = (0, 0, 255)
        
        cv2.putText(traj, f"Frame: {vo.id}", (20, 40), cv2.FONT_HERSHEY_PLAIN, 1, (255,255,255), 1)
        cv2.putText(traj, "Scale: {:.2f} (W/S)".format(scale), (20, 60), cv2.FONT_HERSHEY_PLAIN, 1, (255,255,255), 1)
        
        cv2.imshow('Camera', vo.current_frame)
        cv2.imshow('Trajectory', traj)

        key = cv2.waitKey(1)
        if key == 27: break
        if key == ord('w'): scale *= 1.1
        if key == ord('s'): scale *= 0.9
        if key == ord('a'): offset_x += 20
        if key == ord('d'): offset_x -= 20
        if key == ord('q'): offset_y += 20
        if key == ord('e'): offset_y -= 20

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()