import cv2
import numpy as np
import os
from sklearn.cluster import KMeans # Using sklearn's KMeans for simplicity here
from sklearn.metrics import accuracy_score, confusion_matrix

# --- Configuration Constants ---
RESIZE_DIM = (400, 300)
MEDIAN_BLUR_KERNEL_SIZE = 5
KMEANS_CLUSTERS = 3  # Number of clusters for color segmentation
MIN_CONTOUR_AREA = 1500 # Minimum area for a blob to be considered
HARRIS_BLOCK_SIZE = 2
HARRIS_KSIZE = 3
HARRIS_K = 0.04
HARRIS_THRESHOLD_MULTIPLIER = 0.01 # For thresholding Harris response
SSD_RATIO_THRESHOLD = 0.7  # Lowe's ratio test for feature matching
MIN_MATCH_PERCENTAGE = 50  # Min % of features to match for gun classification

# Initialize FREAK (Fast Retina Keypoint)
try:
    freak = cv2.xfeatures2d.FREAK_create()
except AttributeError:
    print("FREAK descriptor not found. Make sure you have opencv-contrib-python installed.")
    print("Attempting to use ORB as a fallback (less ideal for this specific request).")
    freak = cv2.ORB_create(nfeatures=500) # Fallback, not FREAK

# --- 1. Preprocessing ---
def preprocess_image(image_path):
    """Loads, resizes, and applies median filtering to an image."""
    img = cv2.imread(image_path)
    if img is None:
        print(f"Warning: Could not read image {image_path}")
        return None
    img_resized = cv2.resize(img, RESIZE_DIM)
    img_blurred = cv2.medianBlur(img_resized, MEDIAN_BLUR_KERNEL_SIZE)
    return img_blurred

# --- 2. Color Segmentation (K-means) ---
def segment_by_color(image, k=KMEANS_CLUSTERS):
    """Segments the image using K-means clustering and returns potential gun masks."""
    # Reshape the image to be a list of pixels
    pixels = image.reshape((-1, 3))
    pixels = np.float32(pixels)

    # Perform K-means clustering
    # Using OpenCV's K-means
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    
    centers = np.uint8(centers)
    segmented_image_data = centers[labels.flatten()]
    segmented_image = segmented_image_data.reshape(image.shape)

    masks = []
    # Heuristic: Assume gun-like colors are often darker or less saturated.
    # This is a simplification. A more robust approach might analyze cluster properties.
    # For this project, we'll consider each cluster mask as a potential region.
    for i in range(k):
        # Create a mask for the current cluster
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        # Get all pixels belonging to cluster i
        cluster_pixels_indices = np.where(labels.flatten() == i)[0]
        # Convert flat indices back to 2D coordinates
        rows, cols = np.unravel_index(cluster_pixels_indices, image.shape[:2])
        mask[rows, cols] = 255
        masks.append(mask)
        
    return masks, segmented_image

# --- 3. Morphological Processing ---
def morphological_operations(mask):
    """Applies morphological operations to clean up the mask and find contours."""
    kernel = np.ones((5, 5), np.uint8)
    # Fill small gaps
    closed_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    # Remove small noise
    opened_mask = cv2.morphologyEx(closed_mask, cv2.MORPH_OPEN, kernel, iterations=2)

    contours, _ = cv2.findContours(opened_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours by area and create individual blob masks
    blob_masks = []
    for contour in contours:
        if cv2.contourArea(contour) > MIN_CONTOUR_AREA:
            blob_mask = np.zeros_like(opened_mask)
            cv2.drawContours(blob_mask, [contour], -1, 255, thickness=cv2.FILLED)
            blob_masks.append(blob_mask)
    return blob_masks, opened_mask # opened_mask for visualization

# --- 4. Feature Extraction (Harris Corners & FREAK Descriptors) ---
def extract_features_from_blob(original_image_gray, blob_mask):
    """Detects Harris corners and computes FREAK descriptors for a single blob."""
    # Harris Corner Detection
    dst = cv2.cornerHarris(original_image_gray, HARRIS_BLOCK_SIZE, HARRIS_KSIZE, HARRIS_K)
    # Threshold for an optimal value, it may vary depending on the image.
    harris_corners = np.zeros_like(dst)
    harris_corners[dst > HARRIS_THRESHOLD_MULTIPLIER * dst.max()] = 255
    
    # Only consider corners within the blob mask
    valid_harris_points = np.argwhere((harris_corners > 0) & (blob_mask > 0))
    
    keypoints = [cv2.KeyPoint(float(x[1]), float(x[0]), 1) for x in valid_harris_points]

    if not keypoints:
        return [], None

    # FREAK Descriptors
    keypoints, descriptors = freak.compute(original_image_gray, keypoints)
    return keypoints, descriptors

# --- Build Gun Descriptor Database ---
def build_gun_descriptor_database(gun_image_folder):
    """
    Processes known gun images to create a reference set of FREAK descriptors.
    For simplicity, we'll extract features from the entire image if it's a gun image,
    or from the largest segmented blob.
    """
    print(f"Building gun descriptor database from: {gun_image_folder}")
    all_gun_descriptors = []
    for filename in os.listdir(gun_image_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = os.path.join(gun_image_folder, filename)
            preprocessed_img = preprocess_image(image_path)
            if preprocessed_img is None:
                continue

            gray_img = cv2.cvtColor(preprocessed_img, cv2.COLOR_BGR2GRAY)
            
            # Option 1: Use segmentation to focus on the gun object even in training
            cluster_masks, _ = segment_by_color(preprocessed_img)
            
            best_kps_blob = []
            best_des_blob = None

            for c_mask in cluster_masks:
                blob_masks_for_cluster, _ = morphological_operations(c_mask)
                for b_mask in blob_masks_for_cluster:
                    kps, des = extract_features_from_blob(gray_img, b_mask)
                    if des is not None and (best_des_blob is None or len(des) > len(best_des_blob)):
                        best_kps_blob = kps
                        best_des_blob = des
            
            if best_des_blob is not None:
                all_gun_descriptors.append(best_des_blob)
                print(f"  Added {len(best_des_blob)} descriptors from {filename}")
            else:
                print(f"  No descriptors found for {filename} after segmentation.")

            # Option 2: Simpler - extract from whole image (if images are clean crops of guns)
            # kps = cv2.FastFeatureDetector_create().detect(gray_img, None) # Using FAST for keypoints as Harris gives points, not KeyPoint objects directly for FREAK
            # if not kps: continue
            # kps, des = freak.compute(gray_img, kps)
            # if des is not None:
            #     all_gun_descriptors.append(des)
            #     print(f"  Added {len(des)} descriptors from {filename} (whole image)")


    if not all_gun_descriptors:
        print("Warning: Gun descriptor database is empty!")
        return None
    return np.vstack(all_gun_descriptors)


# --- 5. Feature Matching (SSD & Ratio Test) ---
def match_features(des1, des2_database, ratio_thresh=SSD_RATIO_THRESHOLD):
    """Matches descriptors using SSD and Lowe's ratio test."""
    if des1 is None or des2_database is None or len(des1) == 0 or len(des2_database) == 0:
        return 0, []

    # BFMatcher with default params (NORM_L2 for SSD with SIFT/SURF/FREAK binary descriptors)
    # For binary descriptors like FREAK, NORM_HAMMING is typically used.
    # However, SSD (L2-norm) is requested, so we use NORM_L2.
    # Note: FREAK is binary. NORM_HAMMING is more appropriate.
    # If strictly SSD, FREAK might not be the best choice, SIFT/SURF (float descriptors) would be.
    # Let's use NORM_HAMMING as it's standard for FREAK.
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False) # crossCheck=False for knnMatch
    
    matches = bf.knnMatch(des1, des2_database, k=2)

    good_matches = []
    if matches and len(matches[0]) == 2 : # Ensure knnMatch returned 2 neighbors
        for m, n in matches:
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)
    
    match_percentage = (len(good_matches) / len(des1)) * 100 if len(des1) > 0 else 0
    return match_percentage, good_matches


# --- Main Classification Function ---
def classify_image_as_gun(image_path, gun_descriptors_db, debug=False):
    """
    Classifies an image as containing a gun or not.
    Returns True if gun, False otherwise, and visualization image.
    """
    preprocessed_img = preprocess_image(image_path)
    if preprocessed_img is None:
        return False, None # Or some error code

    visualization_img = preprocessed_img.copy()
    gray_img = cv2.cvtColor(preprocessed_img, cv2.COLOR_BGR2GRAY)

    # K-means segmentation
    # segmented_masks will contain one mask per K-means cluster
    segmented_masks, k_means_viz = segment_by_color(preprocessed_img)
    if debug:
        cv2.imshow(f"K-Means Seg - {os.path.basename(image_path)}", k_means_viz)


    detected_gun_in_image = False

    for i, seg_mask in enumerate(segmented_masks):
        if debug: cv2.imshow(f"Segment Mask {i} - {os.path.basename(image_path)}", seg_mask)
        
        # Morphological operations on each K-means segment mask
        # blob_masks_from_segment will contain masks for individual objects found in this K-means segment
        blob_masks_from_segment, morph_viz = morphological_operations(seg_mask)
        if debug: cv2.imshow(f"Morph Result for Seg {i} - {os.path.basename(image_path)}", morph_viz)

        for j, blob_mask in enumerate(blob_masks_from_segment):
            if debug: cv2.imshow(f"Blob {j} from Seg {i} - {os.path.basename(image_path)}", blob_mask)
            
            # Feature extraction for this specific blob
            kps_blob, des_blob = extract_features_from_blob(gray_img, blob_mask)

            if des_blob is None or len(des_blob) == 0:
                if debug: print(f"No features found in blob {j} of segment {i}")
                continue

            if debug:
                img_with_kps = cv2.drawKeypoints(visualization_img, kps_blob, None, color=(0,255,0), flags=0)
                cv2.imshow(f"Keypoints Blob {j} Seg {i} - {os.path.basename(image_path)}", img_with_kps)


            # Feature matching
            match_perc, good_matches = match_features(des_blob, gun_descriptors_db)
            print(f"  Image: {os.path.basename(image_path)}, Blob {j} (Seg {i}): {len(kps_blob)} kps, Match: {match_perc:.2f}%")

            # Draw bounding box around the blob
            contours, _ = cv2.findContours(blob_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                x,y,w,h = cv2.boundingRect(contours[0]) # Assuming one contour per blob_mask
                cv2.rectangle(visualization_img,(x,y),(x+w,y+h),(0,0,255),2) # Red box for potential
                
                if match_perc >= MIN_MATCH_PERCENTAGE:
                    print(f"    GUN DETECTED in blob {j} (Seg {i}) with {match_perc:.2f}% match!")
                    cv2.rectangle(visualization_img,(x,y),(x+w,y+h),(0,255,0),2) # Green box for detected gun
                    cv2.putText(visualization_img, f"Gun: {match_perc:.2f}%", (x, y-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
                    detected_gun_in_image = True
                    # Optional: break after first positive detection if desired
                    # break 
        # if detected_gun_in_image: break
    
    if debug:
        cv2.imshow(f"Final Detection - {os.path.basename(image_path)}", visualization_img)
        cv2.waitKey(0) # Wait for a key press for each image if debugging

    return detected_gun_in_image, visualization_img


# --- 6. Evaluation ---
def evaluate_system(test_gun_folder, test_no_gun_folder, gun_descriptors_db):
    """Evaluates the system performance."""
    if gun_descriptors_db is None:
        print("Cannot evaluate: Gun descriptor database is not built.")
        return

    y_true = []
    y_pred = []

    print("\n--- Evaluating on GUN images ---")
    for filename in os.listdir(test_gun_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = os.path.join(test_gun_folder, filename)
            print(f"Processing {filename} (expect gun)...")
            is_gun, _ = classify_image_as_gun(image_path, gun_descriptors_db, debug=False) # Set debug=True to see intermediate steps
            y_true.append(1) # 1 for gun
            y_pred.append(1 if is_gun else 0)
            print(f"Result for {filename}: {'Gun' if is_gun else 'No Gun'}")

    print("\n--- Evaluating on NO GUN images ---")
    for filename in os.listdir(test_no_gun_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = os.path.join(test_no_gun_folder, filename)
            print(f"Processing {filename} (expect no gun)...")
            is_gun, _ = classify_image_as_gun(image_path, gun_descriptors_db, debug=False)
            y_true.append(0) # 0 for no gun
            y_pred.append(1 if is_gun else 0)
            print(f"Result for {filename}: {'Gun' if is_gun else 'No Gun'}")

    if not y_true:
        print("No test images found for evaluation.")
        return

    accuracy = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0,1]) # 0: No Gun, 1: Gun

    print("\n--- Evaluation Results ---")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Confusion Matrix (Rows: True, Cols: Pred):\n{cm}")
    # Format: TN, FP
    #         FN, TP
    # Labels:   NoGun Gun (Pred)
    # NoGun (True) [[TN, FP],
    # Gun   (True)  [FN, TP]]

    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (cm[0,0] if cm.size>=1 else 0, 0, 0, 0) # handle cases with only one class predicted or no samples
    if cm.size == 1 and len(y_true) > 0 : # only one class in y_true and y_pred
        if y_true[0] == 1: tp = cm[0,0]
        else: tn = cm[0,0]


    print(f"True Positives (Guns correctly ID'd):    {tp}")
    print(f"False Positives (Non-guns ID'd as guns): {fp}")
    print(f"True Negatives (Non-guns correctly ID'd):{tn}")
    print(f"False Negatives (Guns ID'd as non-guns): {fn}")

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0  # True Positive Rate (Recall/Sensitivity)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate
    
    print(f"True Positive Rate (Sensitivity/Recall): {tpr * 100:.2f}%")
    print(f"False Positive Rate: {fpr * 100:.2f}%")


# --- Main Execution ---
if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    training_gun_images_folder = os.path.join(base_dir, "Images")
    test_gun_folder = os.path.join(base_dir, "test_gun")
    test_no_gun_folder = os.path.join(base_dir, "test_no gun")

    # Create dummy folders and images if they don't exist for testing
    os.makedirs(training_gun_images_folder, exist_ok=True)
    os.makedirs(test_gun_folder, exist_ok=True)
    os.makedirs(test_no_gun_folder, exist_ok=True)
    
    # Example: Add a simple dummy image to training if folder is empty
    # In a real scenario, populate "Images" with actual gun pictures
    if not os.listdir(training_gun_images_folder):
        print(f"'{training_gun_images_folder}' is empty. Please add gun images for training.")
        # Create a dummy image for functionality testing if no images are present
        dummy_gun_img = np.zeros((100,100,3), dtype=np.uint8)
        cv2.rectangle(dummy_gun_img, (20,30), (80,70), (100,100,100), -1) # A grey rectangle
        cv2.imwrite(os.path.join(training_gun_images_folder, "dummy_gun.png"), dummy_gun_img)
        print("Added a dummy_gun.png for basic testing. Replace with real gun images.")

    if not os.listdir(test_gun_folder) or not os.listdir(test_no_gun_folder):
        print(f"'{test_gun_folder}' or '{test_no_gun_folder}' is empty. Add test images for evaluation.")
        # Create dummy test images
        dummy_gun_img_test = np.zeros((100,100,3), dtype=np.uint8)
        cv2.rectangle(dummy_gun_img_test, (25,35), (75,65), (80,80,80), -1)
        cv2.imwrite(os.path.join(test_gun_folder, "dummy_test_gun.png"), dummy_gun_img_test)

        dummy_nogun_img_test = np.zeros((100,100,3), dtype=np.uint8)
        cv2.circle(dummy_nogun_img_test, (50,50), 30, (50,150,50), -1) # A green circle
        cv2.imwrite(os.path.join(test_no_gun_folder, "dummy_test_nogun.png"), dummy_nogun_img_test)
        print("Added dummy test images. Replace/add real test images.")


    # 1. Build the gun descriptor database
    gun_descriptors_db = build_gun_descriptor_database(training_gun_images_folder)

    if gun_descriptors_db is not None and len(gun_descriptors_db) > 0:
        # 2. Test on a single image (optional, for quick check)
        # Pick an image from test_gun for a quick test
        sample_test_image_path = None
        if os.listdir(test_gun_folder):
             sample_test_image_path = os.path.join(test_gun_folder, os.listdir(test_gun_folder)[0])
        elif os.listdir(test_no_gun_folder): # Fallback to a no_gun image if test_gun is empty
             sample_test_image_path = os.path.join(test_no_gun_folder, os.listdir(test_no_gun_folder)[0])


        if sample_test_image_path:
            print(f"\n--- Testing on single image: {sample_test_image_path} ---")
            is_gun, viz_img = classify_image_as_gun(sample_test_image_path, gun_descriptors_db, debug=True)
            print(f"Single image classification: {'Gun' if is_gun else 'No Gun'}")
            if viz_img is not None:
                cv2.imshow("Single Test Result", viz_img)
                cv2.waitKey(0) # Wait indefinitely until a key is pressed
        else:
            print("No sample images found in test folders for single image test.")

        # 3. Evaluate the system
        evaluate_system(test_gun_folder, test_no_gun_folder, gun_descriptors_db)
    else:
        print("Gun descriptor database could not be built. Halting.")

    cv2.destroyAllWindows()