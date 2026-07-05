import numpy as np
import cv2
import glob
import os
import pickle

class CameraCalibration:
    def __init__(self, cal_dir, nx, ny, debug=False, cache_file='camera_cal/calibration_cache.pkl'):
        """Initialize camera calibration with directory, grid size, and debug mode."""
        self.nx = nx  # Number of inside corners in x
        self.ny = ny  # Number of inside corners in y
        self.debug = debug
        self.mtx = None  # Camera matrix
        self.dist = None  # Distortion coefficients
        self.cache_file = cache_file
        
        # Try to load calibration from cache first
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'rb') as f:
                    cache_data = pickle.load(f)
                    self.mtx = cache_data['camera_matrix']
                    self.dist = cache_data['dist_coeffs']
                    print("Loaded camera calibration from cache.")
                    return
            except Exception as e:
                print(f"Error loading calibration cache: {e}")
        
        # If cache loading fails, proceed with calibration
        try:
            self.calibrate(cal_dir)
            # Save calibration to cache
            if self.mtx is not None and self.dist is not None:
                try:
                    os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
                    with open(self.cache_file, 'wb') as f:
                        pickle.dump({
                            'camera_matrix': self.mtx,
                            'dist_coeffs': self.dist
                        }, f)
                    print("Saved camera calibration to cache.")
                except Exception as e:
                    print(f"Error saving calibration cache: {e}")
        except Exception as e:
            print(f"Error during calibration initialization: {e}")
            self.mtx = None
            self.dist = None

    def calibrate(self, cal_dir):
        """Perform camera calibration using chessboard images with enhanced error handling."""
        images = glob.glob(os.path.join(cal_dir, '*.jpg'))
        if not images:
            print(f"Warning: No calibration images found in {cal_dir}. Skipping calibration.")
            return

        objpoints = []  # 3D points in real world space
        imgpoints = []  # 2D points in image plane

        objp = np.zeros((self.ny * self.nx, 3), np.float32)
        objp[:, :2] = np.mgrid[0:self.nx, 0:self.ny].T.reshape(-1, 2)

        # Track processed images for better debugging
        processed_images = 0
        successful_images = 0

        for fname in images:
            img = cv2.imread(fname)
            if img is None:
                print(f"Warning: Could not read image {fname}. Skipping.")
                continue
            
            processed_images += 1
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Use adaptive thresholding to improve chessboard detection
            gray_eq = cv2.equalizeHist(gray)
            
            # Try multiple methods to find chessboard corners
            ret, corners = cv2.findChessboardCorners(gray, (self.nx, self.ny), None)
            
            # If failed, try with equalized image
            if not ret:
                ret, corners = cv2.findChessboardCorners(gray_eq, (self.nx, self.ny), None)
            
            if ret:
                # Refine corner detection
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                
                imgpoints.append(corners)
                objpoints.append(objp)
                successful_images += 1
                
                if self.debug:
                    img_copy = img.copy()
                    cv2.drawChessboardCorners(img_copy, (self.nx, self.ny), corners, ret)
                    cv2.imshow('Chessboard Corners', img_copy)
                    cv2.waitKey(500)
            else:
                print(f"Warning: No chessboard corners found in {fname}")
        
        cv2.destroyAllWindows()
        print(f"Processed {processed_images} images, found chessboard corners in {successful_images} images.")

        if successful_images < 10:
            print(f"Warning: Only {successful_images} successful calibration images. Calibration may not be reliable.")

        if imgpoints and objpoints:
            # Using more robust calibration flags
            flags = cv2.CALIB_RATIONAL_MODEL | cv2.CALIB_FIX_PRINCIPAL_POINT
            
            ret, self.mtx, self.dist, rvecs, tvecs = cv2.calibrateCamera(
                objpoints, imgpoints, gray.shape[::-1], None, None, 
                flags=flags
            )
            
            # Calculate mean reprojection error
            mean_error = 0
            for i in range(len(objpoints)):
                imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], self.mtx, self.dist)
                error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
                mean_error += error
            
            if len(objpoints) > 0:
                mean_error /= len(objpoints)
                print(f"Mean reprojection error: {mean_error}")
                
                if mean_error > 1.0:
                    print("Warning: High reprojection error. Calibration may not be accurate.")
            
            if not ret:
                print("Warning: Camera calibration failed to converge.")
                self.mtx = None
                self.dist = None
        else:
            print("Warning: No valid chessboard corners found. Calibration not performed.")

    def undistort(self, img):
        """Undistort the input image using calibration data."""
        if self.mtx is None or self.dist is None:
            print("Warning: No calibration data available. Returning original image.")
            return img
        
        h, w = img.shape[:2]
        # Get optimal new camera matrix
        newcameramtx, roi = cv2.getOptimalNewCameraMatrix(self.mtx, self.dist, (w, h), 1, (w, h))
        
        # Undistort
        dst = cv2.undistort(img, self.mtx, self.dist, None, newcameramtx)
        
        # Crop the image
        x, y, w, h = roi
        if x == 0 and y == 0 and w == 0 and h == 0:
            # If ROI is invalid, return the uncropped image
            return dst
        else:
            return dst[y:y+h, x:x+w]

# Optional: Ensure the class is the main export if this file is run directly
if __name__ == "__main__":
    cal = CameraCalibration('camera_cal', 9, 6, debug=True)
    print("CameraCalibration instance created.")