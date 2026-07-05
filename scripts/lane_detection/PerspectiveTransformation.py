import cv2
import numpy as np

class PerspectiveTransformation():
    def __init__(self, img_width=960, img_height=540):
        # Store width and height as instance attributes
        self.img_width = img_width
        self.img_height = img_height
        
        # Improved source points for better lane capture
        # Points are ordered: bottom left, bottom right, top left, top right
        self.src = np.float32([
            [img_width * 0.18, img_height * 0.98],  # Bottom left (moved down and left)
            [img_width * 0.85, img_height * 0.98],  # Bottom right (moved down and right)
            [img_width * 0.44, img_height * 0.62],  # Top left (adjusted forward)
            [img_width * 0.56, img_height * 0.62]   # Top right (adjusted forward)
        ])
        
        # Improved destination points for more natural perspective and better curve detection
        self.dst = np.float32([
            [img_width * 0.25, img_height],         # Bottom left (moved right)
            [img_width * 0.75, img_height],         # Bottom right (moved left)
            [img_width * 0.25, 0],                  # Top left
            [img_width * 0.75, 0]                   # Top right
        ])
        
        # Calculate transformation matrices
        self.M = cv2.getPerspectiveTransform(self.src, self.dst)
        self.Minv = cv2.getPerspectiveTransform(self.dst, self.src)
        print(f"Initialized PerspectiveTransformation with img_width={img_width}, img_height={img_height}")

    def forward(self, img):
        """Transform image to bird's eye view"""
        # Ensure image has proper size
        if img.shape[1] != self.img_width or img.shape[0] != self.img_height:
            img = cv2.resize(img, (self.img_width, self.img_height))
            
        # Apply perspective transformation with improved interpolation
        warped = cv2.warpPerspective(img, self.M, (self.img_width, self.img_height), 
                                     flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        
        # Add additional preprocessing to enhance lane visibility
        if len(warped.shape) == 3:
            # For color images, enhance contrast
            warped_yuv = cv2.cvtColor(warped, cv2.COLOR_BGR2YUV)
            warped_yuv[:,:,0] = cv2.equalizeHist(warped_yuv[:,:,0])
            warped_enhanced = cv2.cvtColor(warped_yuv, cv2.COLOR_YUV2BGR)
            return warped_enhanced
        else:
            # For binary images, enhance with morphological operations
            kernel = np.ones((3,3), np.uint8)
            warped_enhanced = cv2.morphologyEx(warped, cv2.MORPH_CLOSE, kernel)
            return warped_enhanced

    def backward(self, img):
        """Transform bird's eye view back to original perspective"""
        # Ensure image has proper size
        if img.shape[1] != self.img_width or img.shape[0] != self.img_height:
            img = cv2.resize(img, (self.img_width, self.img_height))
        
        # Make sure input is 3-channel for consistency
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        
        # Apply inverse perspective transformation with improved interpolation
        unwarped = cv2.warpPerspective(img, self.Minv, (self.img_width, self.img_height), 
                                      flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        
        return unwarped

    def get_source_points(self):
        """Return source points for visualization"""
        return self.src
        
    def visualize_transformation(self, img):
        """Visualize the perspective transformation with source and destination points"""
        # Create a copy of the image
        vis_img = img.copy()
        
        # Draw the source points
        for point in self.src:
            cv2.circle(vis_img, (int(point[0]), int(point[1])), 5, (0, 0, 255), -1)
        
        # Connect the source points to form the region of interest
        cv2.polylines(vis_img, [np.int32(self.src)], True, (0, 255, 0), 2)
        
        # Apply the forward transformation
        warped = self.forward(img)
        
        # Draw the destination points
        dst_vis = warped.copy()
        for point in self.dst:
            cv2.circle(dst_vis, (int(point[0]), int(point[1])), 5, (0, 0, 255), -1)
        
        # Connect the destination points
        cv2.polylines(dst_vis, [np.int32(self.dst)], True, (0, 255, 0), 2)
        
        # Create a composite image
        h_concat = cv2.hconcat([vis_img, dst_vis])
        
        return h_concat