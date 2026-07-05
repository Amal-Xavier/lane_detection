import cv2
import numpy as np

class Thresholding:
    def __init__(self):
        # Enhanced color thresholds for lane detection
        self.yellow_lower = np.array([15, 80, 80], dtype=np.uint8)    # Yellow in HSV
        self.yellow_upper = np.array([35, 255, 255], dtype=np.uint8)  
        
        # Improved white detection using HLS color space
        self.white_lower = np.array([0, 200, 0], dtype=np.uint8)     # White in HLS
        self.white_upper = np.array([255, 255, 50], dtype=np.uint8)  
        
        # Sobel operator parameters
        self.sobel_kernel = 9
        self.sobel_thresh_x = (20, 100)
        self.sobel_thresh_y = (20, 100)
        self.mag_thresh_range = (30, 100)  # Renamed from mag_thresh to avoid conflict
        self.dir_thresh = (0.7, 1.3)
        
        # Canny edge detection thresholds
        self.low_threshold = 50
        self.high_threshold = 150
        
        # Initialize ROI vertices
        self.roi_vertices = None

    def color_select(self, img):
        """Extract yellow and white lane markings with advanced filtering"""
        # Convert BGR to RGB if necessary
        if len(img.shape) == 3 and img.shape[2] == 3:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = img
            
        # Convert to HSV color space for yellow detection
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        yellow_mask = cv2.inRange(hsv, self.yellow_lower, self.yellow_upper)

        # Convert to HLS color space for white detection
        hls = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HLS)
        white_mask = cv2.inRange(hls, self.white_lower, self.white_upper)

        # Combine masks
        combined_mask = cv2.bitwise_or(yellow_mask, white_mask)
        
        # Apply advanced morphological operations
        kernel = np.ones((5, 5), np.uint8)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        
        return combined_mask

    def abs_sobel_thresh(self, gray, orient='x', sobel_kernel=3, thresh=(0, 255)):
        """Apply Sobel operator and threshold"""
        if orient == 'x':
            sobel = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=sobel_kernel)
        else:
            sobel = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=sobel_kernel)
            
        abs_sobel = np.absolute(sobel)
        scaled_sobel = np.uint8(255 * abs_sobel / np.max(abs_sobel))
        binary_output = np.zeros_like(scaled_sobel)
        binary_output[(scaled_sobel >= thresh[0]) & (scaled_sobel <= thresh[1])] = 255
        
        return binary_output

    def mag_thresh(self, gray, sobel_kernel=3, mag_thresh=(0, 255)):
        """Apply magnitude threshold of Sobel operator"""
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=sobel_kernel)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=sobel_kernel)
        
        mag = np.sqrt(sobelx**2 + sobely**2)
        scaled_mag = np.uint8(255 * mag / np.max(mag))
        
        binary_output = np.zeros_like(scaled_mag)
        binary_output[(scaled_mag >= mag_thresh[0]) & (scaled_mag <= mag_thresh[1])] = 255
        
        return binary_output

    def dir_threshold(self, gray, sobel_kernel=3, thresh=(0, np.pi/2)):
        """Apply direction threshold of Sobel operator"""
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=sobel_kernel)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=sobel_kernel)
        
        abs_sobelx = np.absolute(sobelx)
        abs_sobely = np.absolute(sobely)
        
        direction = np.arctan2(abs_sobely, abs_sobelx)
        
        binary_output = np.zeros_like(direction)
        binary_output[(direction >= thresh[0]) & (direction <= thresh[1])] = 255
        
        return binary_output

    def noisereduce(self, img):
        """Apply enhanced noise reduction"""
        # Apply bilateral filter - preserves edges while removing noise
        return cv2.bilateralFilter(img, 9, 75, 75)

    def canny(self, img):
        """Apply Canny edge detection"""
        return cv2.Canny(img, self.low_threshold, self.high_threshold)

    def region_of_select(self, img, vertices):
        """Apply region of interest mask"""
        # Define a blank mask to start with
        mask = np.zeros_like(img)
        
        # Define a 3 channel or 1 channel color to fill the mask with depending on the input image
        if len(img.shape) > 2:
            channel_count = img.shape[2]
            ignore_mask_color = (255,) * channel_count
        else:
            ignore_mask_color = 255
            
        # Fill pixels inside the polygon defined by "vertices" with the fill color
        cv2.fillPoly(mask, vertices, ignore_mask_color)
        
        # Return the image only where mask pixels are nonzero
        masked_image = cv2.bitwise_and(img, mask)
        return masked_image

    def adaptive_threshold(self, gray):
        """Apply adaptive thresholding for varying lighting conditions"""
        # Use CLAHE (Contrast Limited Adaptive Histogram Equalization) to improve contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        equalized = clahe.apply(gray)
        
        # Apply adaptive thresholding
        return cv2.adaptiveThreshold(equalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                    cv2.THRESH_BINARY, 11, 2)

    def combined_threshold(self, img):
        """Apply combined thresholding for robust lane detection"""
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        # Apply Sobel thresholds
        gradx = self.abs_sobel_thresh(gray, orient='x', sobel_kernel=self.sobel_kernel, 
                                      thresh=self.sobel_thresh_x)
        grady = self.abs_sobel_thresh(gray, orient='y', sobel_kernel=self.sobel_kernel, 
                                      thresh=self.sobel_thresh_y)
        mag_binary = self.mag_thresh(gray, sobel_kernel=self.sobel_kernel, 
                                     mag_thresh=self.mag_thresh_range)  # Updated to use renamed variable
        dir_binary = self.dir_threshold(gray, sobel_kernel=self.sobel_kernel, 
                                       thresh=self.dir_thresh)
        
        # Combine Sobel filters
        sobel_combined = np.zeros_like(gradx)
        sobel_combined[((gradx == 255) & (grady == 255)) | 
                       ((mag_binary == 255) & (dir_binary == 255))] = 255
        
        # Get color thresholds
        color_binary = self.color_select(img)
        
        # Combine all thresholds
        combined_binary = np.zeros_like(gradx)
        combined_binary[(color_binary == 255) | (sobel_combined == 255)] = 255
        
        return combined_binary

    def forward(self, img):
        """Process image to extract lane markings with advanced filtering"""
        # Make a copy to avoid modifying the original
        img_copy = img.copy()
        
        # Apply combined threshold approach
        combined_binary = self.combined_threshold(img_copy)
        
        # Apply noise reduction
        denoised = self.noisereduce(combined_binary)
        
        # Define dynamic region of interest vertices
        imshape = img.shape
        # Calculate ROI vertices based on image dimensions
        vertices = np.array([[
            [imshape[1] * 0.1, imshape[0]],                  # Bottom left
            [imshape[1] * 0.45, imshape[0] * 0.6],           # Top left
            [imshape[1] * 0.55, imshape[0] * 0.6],           # Top right
            [imshape[1] * 0.9, imshape[0]]                   # Bottom right
        ]], dtype=np.int32)
        
        # Apply region of interest
        masked_edges = self.region_of_select(denoised, vertices)
        
        # Store ROI vertices for visualization
        self.roi_vertices = vertices
        
        return masked_edges

    def plot(self, img):
        """Draw ROI on the original image for debugging"""
        if self.roi_vertices is None:
            return img
            
        overlay = img.copy()
        cv2.polylines(overlay, self.roi_vertices, True, (0, 255, 0), 2)
        return overlay