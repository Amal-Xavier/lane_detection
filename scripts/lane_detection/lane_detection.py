import cv2
import numpy as np
import os
import time
from collections import deque
from scripts.lane_detection.CameraCalibration import CameraCalibration
from scripts.lane_detection.Thresholding import Thresholding
from scripts.lane_detection.PerspectiveTransformation import PerspectiveTransformation
from scripts.lane_detection.LaneLines import LaneLines

class LaneDetectionPipeline:
    def __init__(self, video_path, calibration_dir='camera_cal', nx=9, ny=6, debug_mode=False):
        self.video_path = video_path
        self.debug_mode = debug_mode
        
        # Initialize video capture
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video at {video_path}. Please check the file path.")

        # Get video properties
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(f"Video resolution: {self.width}x{self.height}, FPS: {self.fps}")
        
        # Setup components
        try:
            self.calibration = CameraCalibration(calibration_dir, nx, ny, debug=False)
            if self.calibration.mtx is None:
                print("Warning: Camera calibration matrix is None. Proceeding without calibration.")
                self.calibration = None
        except Exception as e:
            print(f"Warning: Camera calibration failed - {e}. Proceeding without calibration.")
            self.calibration = None
        
        self.thresholding = Thresholding()
        self.transform = PerspectiveTransformation(img_width=self.width, img_height=self.height)
        self.lane_lines = LaneLines(smoothing_window=8)  # This now works with the updated LaneLines
        
        # Performance tracking
        self.frame_times = deque(maxlen=30)
        self.processing_fps = 0
        
        # Frame skipping for performance
        self.frame_skip = 1  # Process every frame by default
        
        # Debug directory
        self.debug_dir = "debug_frames"
        if not os.path.exists(self.debug_dir):
            os.makedirs(self.debug_dir)
        
        # Initialize windows
        cv2.namedWindow("Lane Detection", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Lane Detection", 800, 600)
        
        if self.debug_mode:
            self._create_debug_windows()

    def _create_debug_windows(self):
        """Create debug windows for visualization"""
        cv2.namedWindow("Thresholded Image", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Thresholded Image", 800, 600)
        cv2.namedWindow("Warped Image", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Warped Image", 800, 600)
        cv2.namedWindow("Lane Result", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Lane Result", 800, 600)
        cv2.namedWindow("Source Points", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Source Points", 800, 600)

    def _destroy_debug_windows(self):
        """Destroy debug windows"""
        cv2.destroyWindow("Thresholded Image")
        cv2.destroyWindow("Warped Image")
        cv2.destroyWindow("Lane Result")
        cv2.destroyWindow("Source Points")

    def _calculate_performance(self, start_time):
        """Calculate processing performance"""
        elapsed = time.time() - start_time
        self.frame_times.append(elapsed)
        self.processing_fps = 1.0 / (sum(self.frame_times) / len(self.frame_times))

    def _add_performance_overlay(self, frame):
        """Add performance metrics to the frame"""
        cv2.putText(frame, f"FPS: {self.processing_fps:.1f}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        return frame

    def _save_debug_frames(self, frame_count, frame, debug_frame, edges, warped_edges, lane_result, result):
        """Save debug frames to disk"""
        cv2.imwrite(os.path.join(self.debug_dir, f"frame_{frame_count}_original.jpg"), frame)
        cv2.imwrite(os.path.join(self.debug_dir, f"frame_{frame_count}_source_points.jpg"), debug_frame)
        cv2.imwrite(os.path.join(self.debug_dir, f"frame_{frame_count}_thresholded.jpg"), edges)
        cv2.imwrite(os.path.join(self.debug_dir, f"frame_{frame_count}_warped.jpg"), warped_edges)
        cv2.imwrite(os.path.join(self.debug_dir, f"frame_{frame_count}_lane_result.jpg"), lane_result)
        cv2.imwrite(os.path.join(self.debug_dir, f"frame_{frame_count}_output.jpg"), result)
        print(f"Saved debug frames at frame {frame_count}")

    def _process_frame(self, frame):
        """Process a single frame through the pipeline"""
        # Step 1: Undistort frame if calibration is available
        undistorted_frame = frame.copy() if self.calibration is None else self.calibration.undistort(frame)
        
        # Create debug frame with source points
        debug_frame = undistorted_frame.copy()
        src_points = self.transform.get_source_points()
        for point in src_points:
            cv2.circle(debug_frame, (int(point[0]), int(point[1])), 5, (0, 0, 255), -1)

        # Step 2: Apply thresholding (enhanced version)
        edges = self.thresholding.forward(undistorted_frame)
        
        # Ensure edges is a binary image
        if len(edges.shape) > 2:
            edges = cv2.cvtColor(edges, cv2.COLOR_BGR2GRAY)
        _, edges = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY)
        
        # Step 3: Apply perspective transformation
        warped_edges = self.transform.forward(edges)
        
        # Step 4: Detect lane lines
        lane_result = self.lane_lines.forward(warped_edges)
        
        # Step 5: Reverse perspective transformation
        # Make sure lane_result is consistently in BGR format
        if len(lane_result.shape) == 2:
            lane_result = cv2.cvtColor(lane_result, cv2.COLOR_GRAY2BGR)
        elif lane_result.shape[2] == 1:
            lane_result = cv2.cvtColor(lane_result, cv2.COLOR_GRAY2BGR)
        
        # Perform the inverse perspective transform
        inv_perspective = self.transform.backward(lane_result)
        
        # Step 6: Combine original frame with lane detections
        # Ensure both frames have the same shape and type
        if undistorted_frame.shape != inv_perspective.shape:
            print(f"Shape mismatch: undistorted_frame {undistorted_frame.shape} vs inv_perspective {inv_perspective.shape}")
            # Resize inv_perspective to match undistorted_frame
            inv_perspective = cv2.resize(inv_perspective, (undistorted_frame.shape[1], undistorted_frame.shape[0]))
        
        # Convert to same data type if necessary
        undistorted_frame = undistorted_frame.astype(np.uint8)
        inv_perspective = inv_perspective.astype(np.uint8)
        
        # Combine the original frame with the lane detection overlay
        result = cv2.addWeighted(undistorted_frame, 0.8, inv_perspective, 0.7, 0)
        
        # Add text overlay with curvature and position
        result = self.lane_lines.plot(result)
        
        # Add performance metrics
        result = self._add_performance_overlay(result)
        
        return result, debug_frame, edges, warped_edges, lane_result

    def run(self):
        """Run the lane detection pipeline on the video"""
        frame_count = 0
        
        try:
            while self.cap.isOpened():
                # Start timing
                start_time = time.time()
                
                # Read frame
                ret, frame = self.cap.read()
                if not ret:
                    print("End of video or error reading frame. Exiting...")
                    break

                frame_count += 1
                if frame_count % self.frame_skip != 0:
                    continue

                # Process the frame
                result, debug_frame, edges, warped_edges, lane_result = self._process_frame(frame)
                
                # Calculate performance
                self._calculate_performance(start_time)
                
                # Save debug frames periodically
                if frame_count % 30 == 0:
                    self._save_debug_frames(frame_count, frame, debug_frame, edges, warped_edges, lane_result, result)

                # Display results
                cv2.imshow("Lane Detection", result)
                if self.debug_mode:
                    cv2.imshow("Thresholded Image", edges)
                    cv2.imshow("Warped Image", warped_edges)
                    cv2.imshow("Lane Result", lane_result)
                    cv2.imshow("Source Points", debug_frame)

                # Handle user input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('d'):
                    self.debug_mode = not self.debug_mode
                    print(f"Debug mode {'enabled' if self.debug_mode else 'disabled'}")
                    if self.debug_mode:
                        self._create_debug_windows()
                    else:
                        self._destroy_debug_windows()
                elif key == ord('s'):
                    # Adjust frame skip for performance
                    self.frame_skip = max(1, self.frame_skip + 1) if self.frame_skip < 10 else 1
                    print(f"Frame skip set to {self.frame_skip}")
                elif key == ord('q'):
                    print("User requested to quit.")
                    break

        except KeyboardInterrupt:
            print("Pipeline stopped by user.")
        except Exception as e:
            import traceback
            print(f"An error occurred: {e}")
            print(traceback.format_exc())
        finally:
            self.cap.release()
            cv2.destroyAllWindows()

# Run the pipeline if this script is executed directly
if __name__ == "__main__":
    try:
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        video_path = os.path.join(project_root, "test_video", "project_video.mp4")
        pipeline = LaneDetectionPipeline(video_path, debug_mode=False)
        pipeline.run()
    except Exception as e:
        print(f"Fatal error: {e}")
        import traceback
        traceback.print_exc()