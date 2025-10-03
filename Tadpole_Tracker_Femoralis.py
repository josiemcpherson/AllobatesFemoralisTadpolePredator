#This file was based on Tadpole_Tracker by Cammy Beyts https://github.com/cammybeyts/Tadpole_tracker


import cv2
import os
import numpy as np
from collections import deque
import Tracking_functions1 as tc

# ============================================================================
# LIBRARY IMPORTS
# ============================================================================
# cv2: OpenCV library for video processing and computer vision
# os: Operating system interface for file path operations
# numpy: Numerical computing library for array operations
# deque: Double-ended queue for efficient append/pop operations
# tc: Custom tracking functions module containing helper functions


# ============================================================================
# CONFIGURATION PARAMETERS
# ============================================================================
# These values control the sensitivity and behavior of the tracking algorithm

# Background subtraction threshold - determines how different a pixel must be 
# from the background to be considered part of a moving object
# Lower values = more sensitive (detects smaller movements)
# Higher values = less sensitive (only detects larger movements)
# Typical range: 90-150
sub_varThreshold = 90

# Learning rate for background subtraction model
# -1 = automatic learning rate (default)
# 0.05 = slower learning (good for videos with gradual lighting changes)
sub_learn_rate = -1

# Gaussian blur kernel size for noise reduction
# (1,1) = minimal blur, use for small tadpoles
# (5,5) = more blur, use for larger tadpoles to reduce noise
blur_kernal = (1, 1)

# Area thresholds (in pixels) - will be set by user drawing rectangles
# These filter out objects that are too small (noise) or too large (artefacts)
min_area = 1  # Placeholder value, will be recalculated based on user input
max_area = 1  # Placeholder value, will be recalculated based on user input

# Movement threshold (in pixels) - used to detect unrealistic jumps in position
# Helps filter out tracking errors where the tadpole appears to teleport
large_movement_threshold = 1  # Placeholder value, calculated from drawn rectangle

# Video playback settings
start_position = 2  # Starting position in seconds
start_frame = start_position  # Convert seconds to frame number (will be multiplied by fps)

# Multipliers for calculating tracking area from user-drawn rectangle
min_area_multiplier = 0.4  # Minimum tracked area = 40% of drawn rectangle
max_area_multiplier = 1.3  # Maximum tracked area = 130% of drawn rectangle

# Initialize variables that will be set during program execution
key = None  # Stores keyboard input for user interaction
cap = None  # Video capture object placeholder
frame_count = 0  # Counter to track which frame is being processed


# ============================================================================
# WINDOW MANAGEMENT SYSTEM
# ============================================================================
# Dictionary to track which OpenCV windows are currently open
# Helps prevent errors from trying to close already-closed windows
windows = {
    'Draw Tracking Arena': False,
    'Draw Area to Track': False
}

def create_window(window_name, image):
    """
    Create and display an OpenCV window with the given image.
    Updates the windows dictionary to track that this window is open.
    """
    cv2.imshow(window_name, image)
    windows[window_name] = True

def destroy_window(window_name):
    """
    Close an OpenCV window and update the tracking dictionary.
    Prevents errors from attempting to close non-existent windows.
    """
    cv2.destroyWindow(window_name)
    windows[window_name] = False


# ============================================================================
# IMAGE ARRAY INITIALISATION
# ============================================================================
# Create blank images for drawing regions of interest (ROI)
# 360x640 is video resolution
img = np.zeros((360, 640, 3), np.uint8)  # Base image for ROI overlay
ROI = np.zeros_like(img)  # Region of Interest mask (tracking arena)


# ============================================================================
# READ INPUT FILE WITH VIDEO LIST
# ============================================================================
# Open text file containing list of videos to process
# Each line contains: BatchID, TadpoleID, TrialID, VideoPath, LeftRight, Behavior
#Change to your file path
myfile = open('C:/Users/s2250312/Documents/phd/FemoralisTadpole/TRACK1.txt', encoding="ISO-8859-1")
myfile = myfile.readlines()

# Extract unique batch numbers to process videos in groups
# Batches allow processing multiple tadpoles from the same experimental group together
batch_numbers = set()

# Skip header line (myfile[1:]) and parse each line to extract batch numbers
for line in myfile[1:]:
    line = line.strip()  # Remove leading/trailing whitespace
    line = line.split()  # Split by whitespace into columns
    BatchID = 0  # Column index for batch identifier
    TadpoleID = 1  # Column index for individual tadpole ID
    TrialID = 2  # Column index for trial number
    columnvid = 3  # Column index for video file path
    LR = 4  # Column index for left/right designation
    batch_numbers.add(line[BatchID])  # Add batch to set (automatically removes duplicates)


# ============================================================================
# MAIN PROCESSING LOOP - ITERATE THROUGH BATCHES
# ============================================================================
for batch in batch_numbers:
    # Reset ROI (Region of Interest) for each new batch
    # This ensures each batch gets its own tracking arena definition
    ROI.fill(0)  # Fill entire array with zeros (black)
    print("Is ROI cleared:", np.count_nonzero(ROI) == 0)
    print("ROI dimensions (width, height):", ROI.shape)
    
    # Reset rectangle coordinates for tracking arena and area selection
    # pt1 = tracking arena (area where tadpole can move)
    # pt2 = reference area (used to calculate size thresholds)
    top_left_pt1 = (0, 0)
    bottom_right_pt1 = (0, 0)
    top_left_pt2 = (0, 0)
    bottom_right_pt2 = (0, 0)

    # ========================================================================
    # INNER LOOP - PROCESS EACH VIDEO IN THE CURRENT BATCH
    # ========================================================================
    for line in myfile[1:]:  # Skip header line
        line = line.strip()
        line = line.split()
        
        # Skip lines that don't belong to the current batch
        BatchID = 0
        if line[BatchID] != batch:
            continue
        
        # Extract metadata from current line
        TadpoleID = 1
        TrialID = 2
        columnvid = 3
        LR = 4  # Left or Right side of arena
        Behav = 5  # Behavior type being recorded
        vidx = (line[columnvid])  # Path to video file

        # Create unique window names for this specific tadpole/trial
        # Allows multiple windows to be open simultaneously without conflicts
        tracking_window_name = f'Tracking Arena for Individual {line[TadpoleID]} on the {line[LR]} {line[Behav]}'
        area_window_name = f'Area of Individual {line[TadpoleID]} to Track on the {line[LR]}  {line[Behav]}'
        
        # Create output filename for tracking results
        # Format: Track_Results/Batch_X_Individual_Y_Trial_Z_Behav_W_LR.txt
        results_fn = ('_'.join(('Track_Results/Batch', batch, 'Individial', line[TadpoleID], 'Trial', line[TrialID], 'Behav', line[Behav], line[LR])))
        suffix = '.txt'
        results_txt = os.path.join(results_fn + suffix)
        
        # Open results file and write header row with column names
        myresults = open(results_txt, 'a')  # 'a' = append mode
        printheader = print('TadpoleID', 'TrialID', 'FrameNo', 'Xcentroid', 'Ycentroid', 
                           'DistX', 'DistY', 'PixelDist', 'CumulPixelDistTrvalled', 
                           'CumulPixelDistInculded', 'InculsionStatus', sep='\t', file=myresults)
        myresults.close()
        myresults = open(results_txt, 'a')

        # ====================================================================
        # CAPTURE FRAME 50 FOR TRACKING ARENA SELECTION
        # ====================================================================
        # Frame 50 is used because it's after any initial camera shake/adjustment
        cap = cv2.VideoCapture(vidx)

        # Skip first 49 frames by reading without processing
        for i in range(49):
            ret, _ = cap.read()
            if not ret:
                print("Error: Failed to read frame ", i)
                break

        # Read the 50th frame - this will be used for drawing tracking arena
        ret, square_image1 = cap.read()
        if not ret:
            print("Error: Failed to read the 50th frame for square_image1")
            break

        # ====================================================================
        # USER INTERACTION - DRAW TRACKING ARENA
        # ====================================================================
        # Display frame and allow user to draw rectangle defining tracking area
        create_window(tracking_window_name, square_image1)
        print("Window 'Draw Tracking Arena' opened.")

        def draw_square1(event, x, y, flags, param):
            """
            Mouse callback function for drawing tracking arena rectangle.
            Left click and drag to define the rectangular tracking area.
            This area will be used to mask out non-arena regions.
            """
            global square_image1, drawing1, top_left_pt1, bottom_right_pt1
            if event == cv2.EVENT_LBUTTONDOWN:  # Mouse button pressed
                drawing1 = True
                top_left_pt1 = (x, y)
            elif event == cv2.EVENT_LBUTTONUP:  # Mouse button released
                drawing1 = False
                bottom_right_pt1 = (x, y)
                # Draw filled white rectangle on the image
                cv2.rectangle(square_image1, top_left_pt1, bottom_right_pt1, (255, 255, 255), -1)

        drawing1 = False  # Flag to track if user is currently drawing
        cv2.setMouseCallback(tracking_window_name, draw_square1)

        # ====================================================================
        # CAPTURE FRAME 50 AGAIN FOR AREA REFERENCE SELECTION
        # ====================================================================
        # Need to re-read because previous image was modified by rectangle drawing
        cap = cv2.VideoCapture(vidx)

        for i in range(49):
            ret, _ = cap.read()
            if not ret:
                print("Error: Failed to read frame ", i)
                break

        ret, square_image2 = cap.read()
        if not ret:
            print("Error: Failed to read the 50th frame for square_image2")
            break

        # ====================================================================
        # USER INTERACTION - DRAW REFERENCE AREA
        # ====================================================================
        # User draws rectangle around typical tadpole size
        # This determines min/max area thresholds and movement threshold
        create_window(area_window_name, square_image2)
        print("Window 'Draw Area' opened.")

        def draw_square2(event, x, y, flags, param):
            """
            Mouse callback function for drawing reference area rectangle.
            This rectangle's dimensions are used to calculate:
            - Minimum tracking area (filters out small noise)
            - Maximum tracking area (filters out large artefacts)
            - Large movement threshold (detects tracking errors)
            """
            global square_image2, drawing2, top_left_pt2, bottom_right_pt2
            if event == cv2.EVENT_LBUTTONDOWN:
                drawing2 = True
                top_left_pt2 = (x, y)
            elif event == cv2.EVENT_LBUTTONUP:
                drawing2 = False
                bottom_right_pt2 = (x, y)
                cv2.rectangle(square_image2, top_left_pt2, bottom_right_pt2, (255, 255, 255), -1)

        drawing2 = False
        cv2.setMouseCallback(area_window_name, draw_square2)

        def check_for_keys():
            """
            Check for keyboard input without blocking.
            Returns the key code if a key was pressed, otherwise continues.
            """
            key = cv2.waitKey(1) & 0xFF
            return key

        # ====================================================================
        # WAIT FOR USER TO FINISH DRAWING RECTANGLES
        # ====================================================================
        # Loop until user presses 'q' (quit) or 's' (start tracking)
        while True:
            cv2.imshow(tracking_window_name, square_image1)
            cv2.imshow(area_window_name, square_image2)
            
            key = check_for_keys()

            if key == ord('q'):  # Quit program
                break
            elif key == ord('s'):  # Start tracking with current rectangles
                break

            # If user has drawn tracking arena, create ROI mask
            # Only create ROI if rectangle has valid dimensions (top-left is actually top-left)
            if top_left_pt1[0] < bottom_right_pt1[0] and top_left_pt1[1] < bottom_right_pt1[1]:
                ROI = cv2.rectangle(img, top_left_pt1, bottom_right_pt1, (255, 255, 255), -1)

            # If user has drawn reference area, calculate tracking parameters
            if top_left_pt2[0] < bottom_right_pt2[0] and top_left_pt2[1] < bottom_right_pt2[1]:
                # Calculate area of drawn rectangle in pixels
                drawn_area = abs(bottom_right_pt2[0] - top_left_pt2[0]) * abs(bottom_right_pt2[1] - top_left_pt2[1])
                
                # Calculate rectangle dimensions
                width = abs(bottom_right_pt2[0] - top_left_pt2[0])
                height = abs(bottom_right_pt2[1] - top_left_pt2[1])
                longest_side_length = max(width, height)
                
                # Set tracking parameters based on drawn area
                # min_area: Objects smaller than this are ignored (noise filtering)
                min_area = drawn_area * min_area_multiplier
                # max_area: Objects larger than this are ignored (artefact filtering)
                max_area = drawn_area * max_area_multiplier
                # large_movement_threshold: Movements larger than this are suspicious
                # Set to 5x the longest side to catch unrealistic position jumps
                large_movement_threshold = 5 * longest_side_length
                print(large_movement_threshold)

        # ====================================================================
        # INITIALISE TRACKING DATA STRUCTURES
        # ====================================================================
        # Deques (double-ended queues) are used for efficient tracking history
        
        # Store previous position for distance calculation
        prev_x = deque(maxlen=1)  # Only keep most recent X coordinate
        prev_y = deque(maxlen=1)  # Only keep most recent Y coordinate
        prev_xy = deque(maxlen=1)  # Only keep most recent (X,Y) tuple
        prev_x.append(0)  # Initialize with origin
        prev_y.append(0)
        prev_xy.append(None)  # None indicates no previous position yet

        # Store tracking trail points for visualisation
        pts = deque(maxlen=100)  # Keep last 100 positions for drawing path
        cxpts = deque(maxlen=2)  # Keep last 2 X positions for distance calculation
        cypts = deque(maxlen=2)  # Keep last 2 Y positions for distance calculation
        dist_travelled = deque()  # Store all distance measurements

        # ====================================================================
        # INITIALISE VIDEO PROCESSING
        # ====================================================================
        cap = cv2.VideoCapture(vidx)
        fps = int(cap.get(cv2.CAP_PROP_FPS))  # Get frames per second of video
        cap.set(1, 1)  # Set video position to frame 1
        end_frame = int(700 * fps)  # Process up to 700 seconds of video
        framecount = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # Total frames in video
        
        # Initialise background subtractor for motion detection
        # History: number of frames used to build background model
        sub_history = 100
        subtractor = cv2.createBackgroundSubtractorMOG2(
            history=sub_history, 
            varThreshold=sub_varThreshold, 
            detectShadows=False  
        )

        # ====================================================================
        # MAIN TRACKING LOOP - PROCESS EACH FRAME
        # ====================================================================
        while True:
            # Read next frame from video
            frame = cap.read()
            frame = frame[1]  # Extract frame data (frame[0] is return status)
            frame_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)  # Current frame number

            # Stop tracking if we've reached the end frame or video ends
            if frame_pos > end_frame:
                myresults.close()
                break
            if frame is None:
                myresults.close()
                break

            # Apply ROI mask - only process pixels within tracking arena
            # Pixels outside arena become black (ignored)
            frame = cv2.bitwise_and(frame, ROI)
            
            # Create binary mask showing where movement is detected
            # Returns: mask, blurred frame, equalized histogram frame
            mask, blur, eq = tc.create_mask(frame, subtractor, sub_learn_rate, blur_kernal)
            
            # Detect tadpole contours in the mask and calculate centroid position
            # Returns: contour, X-coordinate, Y-coordinate, (X,Y) tuple
            c, cx, cy, cxcy = tc.detect_contours(frame, blur, mask, eq, min_area, max_area, prev_x, prev_y, prev_xy)
            print(cx, cy)  # Debug: print current position
            
            # Calculate distance moved since last frame
            # Returns: X-distance, Y-distance, frame distance, cumulative distance,
            #          cumulative included distance, whether this movement was included
            ix, iy, Pixel_dist, cumul_dist_travelled, cumul_dist_included, inclusion_status = tc.calculate_distance(
                cx, cy, cxpts, cypts, dist_travelled, large_movement_threshold
            )

            # Draw tracking line showing tadpole's path
            pts = tc.draw_lines(cxcy, pts, frame, blur, mask)

            # Write tracking data to output file
            # Format: TadpoleID, TrialID, Frame#, X, Y, DistX, DistY, PixelDist, etc.
            printresults = print(line[TadpoleID], line[TrialID], int(frame_pos), cx, cy, 
                               ix, iy, Pixel_dist, cumul_dist_travelled, cumul_dist_included, 
                               inclusion_status, sep='\t', file=myresults)

            # Add HUD (Heads-Up Display) overlay with tracking information
            frame, blur, mask, eq = tc.HUD_info(frame, blur, mask, eq, line, TadpoleID, 
                                                frame_pos, cumul_dist_travelled, inclusion_status)

            # Prepare output display (frame + mask combination)
            output = tc.output(frame, mask, blur, eq, mode="frame+new_mask")

            # Control playback speed
            key = tc.frame_display_time(fps, mode="veryfast_speed")

            # Display tracking visualisation
            cv2.imshow('tadpole_tracker', frame)

            # Check if user pressed 'q' to quit early
            if key == ord('q'):
                cv2.destroyAllWindows()
                break

# ============================================================================
# CLEANUP
# ============================================================================
# Release video capture object and close all windows
cap.release()
cv2.destroyAllWindows()
myresults.close()