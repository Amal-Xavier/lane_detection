import cv2
import numpy as np

class LaneLines:
    def __init__(self, smoothing_window=5):  # Added smoothing_window parameter
        # Initialize lane line parameters
        self.left_fit = None
        self.right_fit = None
        self.prev_left_fit = None
        self.prev_right_fit = None
        self.recent_left_fits = []
        self.recent_right_fits = []
        self.max_history = smoothing_window  # Use smoothing_window instead of fixed value
        self.radius_of_curvature = float('inf')
        self.vehicle_position = 0
        self.smoothing_factor = 0.7  # Slightly reduced for more responsiveness
        self.detection_threshold = 10  # Minimum number of points required for a valid fit
        self.anomaly_threshold = 0.5  # Threshold for detecting anomalous fits

    def sliding_window_polyfit(self, binary_warped):
        """Find lane lines using sliding window approach and polynomial fitting"""
        # Take a histogram of the bottom half of the image
        histogram = np.sum(binary_warped[binary_warped.shape[0]//2:,:], axis=0)
        
        # Create an output image to draw on and visualize the result
        out_img = np.dstack((binary_warped, binary_warped, binary_warped)) * 255
        
        # Find the peak of the left and right halves of the histogram
        midpoint = np.int32(histogram.shape[0]//2)
        leftx_base = np.argmax(histogram[:midpoint])
        rightx_base = np.argmax(histogram[midpoint:]) + midpoint
        
        # Choose the number of sliding windows
        nwindows = 9
        # Set height of windows
        window_height = np.int32(binary_warped.shape[0]//nwindows)
        
        # Identify the x and y positions of all nonzero pixels in the image
        nonzero = binary_warped.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])
        
        # Current positions to be updated for each window
        leftx_current = leftx_base
        rightx_current = rightx_base
        
        # Set the width of the windows +/- margin
        margin = 80
        # Set minimum number of pixels found to recenter window
        minpix = 40
        
        # Create empty lists to receive left and right lane pixel indices
        left_lane_inds = []
        right_lane_inds = []
        
        # Step through the windows one by one
        for window in range(nwindows):
            # Identify window boundaries in x and y
            win_y_low = binary_warped.shape[0] - (window+1)*window_height
            win_y_high = binary_warped.shape[0] - window*window_height
            win_xleft_low = leftx_current - margin
            win_xleft_high = leftx_current + margin
            win_xright_low = rightx_current - margin
            win_xright_high = rightx_current + margin
            
            # Draw the windows on the visualization image
            cv2.rectangle(out_img,(win_xleft_low,win_y_low),(win_xleft_high,win_y_high),(0,255,0), 2) 
            cv2.rectangle(out_img,(win_xright_low,win_y_low),(win_xright_high,win_y_high),(0,255,0), 2) 
            
            # Identify the nonzero pixels in x and y within the window
            good_left_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
                             (nonzerox >= win_xleft_low) & (nonzerox < win_xleft_high)).nonzero()[0]
            good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
                             (nonzerox >= win_xright_low) & (nonzerox < win_xright_high)).nonzero()[0]
            
            # Append these indices to the lists
            left_lane_inds.append(good_left_inds)
            right_lane_inds.append(good_right_inds)
            
            # If you found > minpix pixels, recenter next window
            if len(good_left_inds) > minpix:
                leftx_current = np.int32(np.mean(nonzerox[good_left_inds]))
            if len(good_right_inds) > minpix:        
                rightx_current = np.int32(np.mean(nonzerox[good_right_inds]))
        
        # Concatenate the arrays of indices
        try:
            left_lane_inds = np.concatenate(left_lane_inds)
            right_lane_inds = np.concatenate(right_lane_inds)
        except ValueError:
            # If there are no pixels found, return None
            return None, None, out_img
        
        # Extract left and right line pixel positions
        leftx = nonzerox[left_lane_inds]
        lefty = nonzeroy[left_lane_inds] 
        rightx = nonzerox[right_lane_inds]
        righty = nonzeroy[right_lane_inds]
        
        # Fit a second order polynomial
        left_fit = None
        right_fit = None
        
        # Check if we have enough points for a valid fit
        if len(leftx) > self.detection_threshold:
            left_fit = np.polyfit(lefty, leftx, 2)
        if len(rightx) > self.detection_threshold:
            right_fit = np.polyfit(righty, rightx, 2)
        
        return left_fit, right_fit, out_img

    def hough_lines(self, img):
        """Detect lane lines using Hough transform - used as a fallback"""
        # Improved Hough Transform parameters
        rho = 1                # Distance resolution in pixels
        theta = np.pi / 180    # Angular resolution in radians
        threshold = 20         # Minimum number of votes (increased for robustness)
        min_line_length = 40   # Minimum line length (increased more)
        max_line_gap = 25      # Maximum gap between line segments (increased)

        # Apply Hough Transform
        lines = cv2.HoughLinesP(img, rho, theta, threshold, np.array([]), 
                               minLineLength=min_line_length, maxLineGap=max_line_gap)
        
        return lines

    def is_valid_fit(self, new_fit, prev_fit):
        """Check if the new polynomial fit is valid compared to previous fit"""
        # If we don't have a previous fit, accept the new one
        if prev_fit is None:
            return True
            
        if new_fit is None:
            return False
            
        # Check coefficient differences - focus on quadratic term (curvature)
        # and intercept (position)
        diff_a = abs(new_fit[0] - prev_fit[0])
        diff_c = abs(new_fit[2] - prev_fit[2])
        
        # If the difference is too large, it's likely an anomaly
        if diff_a > self.anomaly_threshold or diff_c > 50:
            return False
            
        return True

    def smooth_fit(self, new_fit, line_fits):
        """Apply smoothing to the polynomial fit using recent history"""
        if new_fit is None:
            if not line_fits:
                return None
            # Return average of recent fits if available
            return np.mean(line_fits, axis=0)
            
        # Add new fit to history and maintain max length
        line_fits.append(new_fit)
        if len(line_fits) > self.max_history:
            line_fits.pop(0)
            
        # Calculate weighted average with more weight to recent fits
        weights = np.linspace(0.5, 1.0, len(line_fits))
        weighted_fits = np.array(line_fits) * weights[:, np.newaxis]
        return np.sum(weighted_fits, axis=0) / np.sum(weights)

    def generate_points(self, fit, yvals):
        """Generate x coordinates for plotting given a polynomial fit and y values"""
        if fit is None:
            return None
            
        # For a second order polynomial: ax^2 + bx + c
        a, b, c = fit
        return a * yvals**2 + b * yvals + c

    def calculate_curvature_and_position(self, img, left_fit, right_fit):
        """Calculate radius of curvature and vehicle position"""
        if left_fit is None or right_fit is None:
            return
        
        # Define conversions in x and y from pixels to meters
        ym_per_pix = 30/720  # meters per pixel in y dimension
        xm_per_pix = 3.7/700  # meters per pixel in x dimension
        
        # Generate points in world space for calculating curvature
        ploty = np.linspace(0, img.shape[0]-1, img.shape[0])
        y_eval = np.max(ploty)
        
        # Extract left and right lane line pixel positions
        leftx = self.generate_points(left_fit, ploty)
        rightx = self.generate_points(right_fit, ploty)
        
        if leftx is None or rightx is None:
            return
        
        # Fit polynomials to x,y in world space
        left_fit_cr = np.polyfit(ploty*ym_per_pix, leftx*xm_per_pix, 2)
        right_fit_cr = np.polyfit(ploty*ym_per_pix, rightx*xm_per_pix, 2)
        
        # Calculate the radii of curvature
        left_curverad = ((1 + (2*left_fit_cr[0]*y_eval*ym_per_pix + left_fit_cr[1])**2)**1.5) / np.absolute(2*left_fit_cr[0])
        right_curverad = ((1 + (2*right_fit_cr[0]*y_eval*ym_per_pix + right_fit_cr[1])**2)**1.5) / np.absolute(2*right_fit_cr[0])
        
        # Average the two curvature radii
        self.radius_of_curvature = (left_curverad + right_curverad) / 2
        
        # Calculate vehicle position
        left_lane_bottom = left_fit[0]*(img.shape[0]**2) + left_fit[1]*img.shape[0] + left_fit[2]
        right_lane_bottom = right_fit[0]*(img.shape[0]**2) + right_fit[1]*img.shape[0] + right_fit[2]
        lane_center = (left_lane_bottom + right_lane_bottom) / 2
        car_center = img.shape[1] / 2
        
        # Calculate offset in meters
        self.vehicle_position = (car_center - lane_center) * xm_per_pix

    def draw_lane_area(self, warped_img, left_fit, right_fit):
        """Draw the lane area onto the warped image"""
        # Generate y values for plotting
        ploty = np.linspace(0, warped_img.shape[0]-1, warped_img.shape[0])
        
        # Generate x values for left and right lanes
        left_fitx = self.generate_points(left_fit, ploty)
        right_fitx = self.generate_points(right_fit, ploty)
        
        if left_fitx is None or right_fitx is None:
            return np.zeros_like(warped_img)
        
        # Create an image to draw the lane area on
        out_img = np.zeros_like(warped_img)
        
        # Convert to 3-channel if it's not already
        if len(out_img.shape) == 2:
            out_img = np.dstack((out_img, out_img, out_img))
        
        # Define lane area polygon points
        lane_pts = np.vstack((np.array([left_fitx, ploty]).T, 
                              np.array([right_fitx, ploty]).T[::-1]))
        
        # Draw lane area
        cv2.fillPoly(out_img, [np.int32(lane_pts)], (0, 255, 0))
        
        return out_img

    def forward(self, img):
        """Process image to detect and draw lane lines"""
        # Ensure input is uint8 for processing
        if img.dtype != np.uint8:
            img = np.uint8(img * 255)
            
        # Convert to binary image if needed
        if len(img.shape) > 2:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)[1]
        else:
            binary = img.copy()
        
        # Try polynomial fitting with sliding window first
        left_fit, right_fit, _ = self.sliding_window_polyfit(binary)
        
        # If sliding window fails, try Hough lines as fallback
        if left_fit is None or right_fit is None:
            lines = self.hough_lines(binary)
            if lines is not None:
                # Process lines to get linear fits
                left_lines = []
                right_lines = []
                img_center = binary.shape[1] / 2
                
                for line in lines:
                    for x1, y1, x2, y2 in line:
                        # Filter out horizontal lines
                        if abs(y2 - y1) < 20:
                            continue
                            
                        slope = (y2 - y1) / (x2 - x1) if (x2 - x1) != 0 else 0
                        
                        # Filter out lines with unusual slopes
                        if abs(slope) < 0.4 or abs(slope) > 2.5:
                            continue
                            
                        # Left lanes have negative slope, right lanes have positive slope
                        if slope < 0 and x1 < img_center and x2 < img_center:  # Left lane
                            left_lines.append((x1, y1, x2, y2, slope))
                        elif slope > 0 and x1 > img_center and x2 > img_center:  # Right lane
                            right_lines.append((x1, y1, x2, y2, slope))
                
                # Convert Hough lines to quadratic fits
                if left_lines:
                    # Extract points for left lines
                    left_points_x = []
                    left_points_y = []
                    for x1, y1, x2, y2, _ in left_lines:
                        left_points_x.extend([x1, x2])
                        left_points_y.extend([y1, y2])
                    
                    # Add some curvature with a quadratic fit if enough points
                    if len(left_points_x) > 4:
                        left_fit = np.polyfit(left_points_y, left_points_x, 2)
                
                if right_lines:
                    # Extract points for right lines
                    right_points_x = []
                    right_points_y = []
                    for x1, y1, x2, y2, _ in right_lines:
                        right_points_x.extend([x1, x2])
                        right_points_y.extend([y1, y2])
                    
                    # Add some curvature with a quadratic fit if enough points
                    if len(right_points_x) > 4:
                        right_fit = np.polyfit(right_points_y, right_points_x, 2)
        
        # Validate fits against previous fits
        if not self.is_valid_fit(left_fit, self.prev_left_fit):
            left_fit = self.prev_left_fit
            
        if not self.is_valid_fit(right_fit, self.prev_right_fit):
            right_fit = self.prev_right_fit
        
        # Apply temporal smoothing
        self.left_fit = self.smooth_fit(left_fit, self.recent_left_fits)
        self.right_fit = self.smooth_fit(right_fit, self.recent_right_fits)
        
        # Store current fits for next frame
        self.prev_left_fit = self.left_fit
        self.prev_right_fit = self.right_fit
        
        # Calculate curvature and position
        self.calculate_curvature_and_position(binary, self.left_fit, self.right_fit)
        
        # Draw the lane area
        result = self.draw_lane_area(binary, self.left_fit, self.right_fit)
        
        # Ensure output is 3-channel
        if len(result.shape) == 2:
            result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
        elif result.shape[2] == 1:
            result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
        
        return result

    def plot(self, img):
        """Add text overlay with curvature and position information"""
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # Handle huge radius of curvature values
        if self.radius_of_curvature > 10000:
            curvature_text = "Radius of Curvature: Straight"
        else:
            curvature_text = f'Radius of Curvature: {int(self.radius_of_curvature)}m'
            
        cv2.putText(img, curvature_text, (50, 50), font, 1, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Add vehicle position with direction
        direction = "right" if self.vehicle_position < 0 else "left"
        text = f'Vehicle is {abs(self.vehicle_position):.2f}m {direction} of center'
        cv2.putText(img, text, (50, 100), font, 1, (255, 255, 255), 2, cv2.LINE_AA)
        
        return img