import cv2
import numpy as np
import os
from sklearn.cluster import KMeans
from matplotlib import pyplot as plt # For optional visualizations

# --- Configuration ---
IMG_WIDTH = 400
IMG_HEIGHT = 300
K_MEANS_CLUSTERS = 3  # Number of clusters for K-means segmentation
HARRIS_BLOCK_SIZE = 2
HARRIS_KSIZE = 3
HARRIS_K = 0.04
FREAK_NB_OCTAVES = 4
SSD_RATIO_TEST = 0.7  # Ratio for Lowe's ratio test
MATCH_THRESHOLD_PERCENT = 0.50 # 50% feature match

# --- 1. Preprocessing ---
def preprocess_image(image_path):
    """Loads, resizes, and applies median filtering to an image."""
    img = cv2.imread(image_path)
    if img is None:
        print(f"Warning: Could not read image {image_path}")
        return None
    img_resized = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img_filtered = cv2.medianBlur(img_resized, 5) # Kernel size 5
    return img_filtered

# --- 2. Color Segmentation (K-means) ---
def segment_by_color(image, k=K_MEANS_CLUSTERS):
    """
    Segments the image using K-means clustering on colors.
    Returns a mask focusing on the 'gun-like' (typically darker) cluster.
    """
    # Reshape the image to be a list of pixels
    pixels = image.reshape((-1, 3))
    pixels = np.float32(pixels)

    # Perform K-means clustering
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

    centers = np.uint8(centers)
    
    # --- Heuristic to select 'gun-colored' cluster ---
    # Assuming guns are generally dark. Find the cluster with the darkest center.
    # Convert centers to grayscale to approximate intensity
    center_intensities = np.mean(centers, axis=1) 
    # For BGR, a simple sum or mean works as a proxy for darkness.
    # A more robust approach might use LAB color space and pick low 'L' values.
    
    darkest_cluster_index = np.argmin(center_intensities)
    
    # Create a mask for the darkest cluster
    segmented_mask = np.zeros(labels.shape, dtype=np.uint8)
    segmented_mask[labels.flatten() == darkest_cluster_index] = 255
    segmented_mask = segmented_mask.reshape((image.shape[0], image.shape[1]))
    
    return segmented_mask, centers[darkest_cluster_index]

# --- 3. Morphological Processing ---
def apply_morphological_ops(mask):
    """Applies morphological operations to clean the mask and find contours."""
    kernel = np.ones((5, 5), np.uint8)
    
    # Closing: Dilate then Erode (fill small holes in foreground)
    closed_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # Opening: Erode then Dilate (remove small noise objects)
    opened_mask = cv2.morphologyEx(closed_mask, cv2.MORPH_OPEN, kernel, iterations=2)
    
    # Find contours on the cleaned mask
    # This helps in processing distinct blobs if any
    contours, _ = cv2.findContours(opened_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Create a final mask containing only significant contours (blobs)
    # This helps if K-means segmentation was too noisy
    final_blob_mask = np.zeros_like(opened_mask)
    if contours:
        # Optional: filter contours by area if needed
        # min_area = (IMG_WIDTH * IMG_HEIGHT) * 0.01 # e.g., 1% of image area
        # significant_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]
        # cv2.drawContours(final_blob_mask, significant_contours, -1, 255, thickness=cv2.FILLED)
        cv2.drawContours(final_blob_mask, contours, -1, 255, thickness=cv2.FILLED)

    return final_blob_mask, contours


# --- 4. Feature Extraction (Harris & FREAK) ---
def extract_features(image, mask):
    """Detects Harris corners on segmented blobs and computes FREAK descriptors."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    keypoints = []
    
    # Harris Corner Detection - using goodFeaturesToTrack for easier KeyPoint generation
    # goodFeaturesToTrack can take a mask directly
    corners = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=100, # Max corners to return
        qualityLevel=0.01,
        minDistance=10, # Min Euclidean distance between corners
        mask=mask, # IMPORTANT: Only detect corners within the segmented mask
        blockSize=HARRIS_BLOCK_SIZE, 
        useHarrisDetector=True, 
        k=HARRIS_K
    )

    if corners is not None:
        for corner in corners:
            x, y = corner.ravel()
            # Create a KeyPoint object: (x, y, size, angle, response, octave, class_id)
            # Size is somewhat arbitrary for Harris; FREAK will use its own scale.
            kp = cv2.KeyPoint(x, y, size=10) 
            keypoints.append(kp)

    # FREAK Descriptors
    freak = cv2.xfeatures2d.FREAK_create(patternScale=22.0, nOctaves=FREAK_NB_OCTAVES)
    if keypoints:
        keypoints, descriptors = freak.compute(gray, keypoints)
        return keypoints, descriptors
    else:
        return [], None

# --- 5. Feature Matching (SSD & Ratio Test) ---
def match_features_ssd(des1, des2, ratio_thresh=SSD_RATIO_TEST):
    """Matches two sets of descriptors using SSD and Lowe's ratio test."""
    if des1 is None or des2 is None or len(des1) == 0 or len(des2) == 0:
        return []

    matches = []
    # Brute-force matching
    for i, d1 in enumerate(des1):
        distances_ssd = []
        for j, d2 in enumerate(des2):
            # SSD: Sum of Squared Differences
            # FREAK descriptors are binary, but the prompt specifies SSD.
            # For binary, Hamming is typical. Here we cast to float for SSD.
            ssd = np.sum((d1.astype(np.float32) - d2.astype(np.float32))**2)
            distances_ssd.append((ssd, j))
        
        if not distances_ssd:
            continue

        distances_ssd.sort(key=lambda x: x[0]) # Sort by distance

        # Ratio test
        if len(distances_ssd) >= 2: # Need at least two matches to apply ratio test
            if distances_ssd[0][0] < ratio_thresh * distances_ssd[1][0]:
                # cv2.DMatch(queryIdx, trainIdx, distance)
                matches.append(cv2.DMatch(i, distances_ssd[0][1], distances_ssd[0][0]))
        elif len(distances_ssd) == 1: # If only one descriptor in des2, consider it a match (no ratio test possible)
            # This can be debated. For strictness, one might require ratio test always.
            # However, if des2 is very small, this might be necessary.
            # For now, let's be somewhat lenient if only one match is possible.
            # A better way might be to set a raw SSD threshold if ratio test isn't possible.
             matches.append(cv2.DMatch(i, distances_ssd[0][1], distances_ssd[0][0]))


    # Alternative using OpenCV's BFMatcher with NORM_L2 (for SSD)
    # bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False) # Use NORM_HAMMING for actual FREAK
    # if des1.dtype != np.float32: des1 = des1.astype(np.float32)
    # if des2.dtype != np.float32: des2 = des2.astype(np.float32)
    # knn_matches = bf.knnMatch(des1, des2, k=2)
    # good_matches = []
    # for m, n in knn_matches:
    #     if m.distance < ratio_thresh * n.distance:
    #         good_matches.append(m)
    # return good_matches
    return matches


# --- 6. Classification ---
def classify_image(image_path, reference_gun_features_list, display_steps=False):
    """
    Processes a single image and classifies if it contains a gun.
    Returns True if a gun is detected, False otherwise.
    Also returns the image with visualizations if display_steps is True.
    """
    original_image = cv2.imread(image_path) # For display
    if original_image is None:
        print(f"Error loading image for classification: {image_path}")
        return False, None
    original_image_resized = cv2.resize(original_image, (IMG_WIDTH, IMG_HEIGHT))
    
    processed_image = preprocess_image(image_path)
    if processed_image is None:
        return False, original_image_resized # Return original if preprocessing fails

    segmented_mask, _ = segment_by_color(processed_image)
    if np.sum(segmented_mask) == 0: # No relevant segment found
        if display_steps: print(f"No significant color segment in {image_path}")
        return False, original_image_resized

    morph_mask, contours = apply_morphological_ops(segmented_mask)
    if np.sum(morph_mask) == 0 or not contours: # No blobs after morphology
        if display_steps: print(f"No blobs after morphology in {image_path}")
        return False, original_image_resized
    
    # We need to process each significant contour (blob) separately
    # For simplicity here, we'll extract features from the combined morph_mask
    # A more advanced system might iterate through contours, create masks for each,
    # and then extract/match features per blob.
    
    query_kp, query_des = extract_features(processed_image, morph_mask)

    if display_steps:
        img_display = original_image_resized.copy()
        # Draw K-Means segmentation mask (e.g., green overlay)
        img_display[segmented_mask > 0] = [0, 255, 0] # Green for K-means raw
        # Draw Morphological mask (e.g., blue on top or separate)
        img_display[morph_mask > 0] = [255, 0, 0] # Blue for Morph result
        if query_kp:
            img_display = cv2.drawKeypoints(img_display, query_kp, None, color=(0,0,255), flags=0)
        cv2.imshow(f"Debug - {os.path.basename(image_path)}", img_display)
        cv2.waitKey(100) # Short delay to show image


    if query_des is None or len(query_des) == 0:
        if display_steps: print(f"No features extracted from {image_path}")
        return False, img_display if display_steps else original_image_resized

    max_match_percentage_overall = 0.0

    for ref_idx, (ref_name, ref_kp, ref_des) in enumerate(reference_gun_features_list):
        if ref_des is None or len(ref_des) == 0:
            continue
            
        matches = match_features_ssd(query_des, ref_des, ratio_thresh=SSD_RATIO_TEST)
        
        # Classification based on percentage of query features matched
        if len(query_kp) > 0: # Avoid division by zero
            match_percentage = len(matches) / len(query_kp)
            max_match_percentage_overall = max(max_match_percentage_overall, match_percentage)
            
            if display_steps and len(matches) > 5 : # only show if some matches
                print(f"  Matches with {ref_name}: {len(matches)}/{len(query_kp)} ({match_percentage*100:.2f}%)")
                # To visualize matches, need the reference image
                # ref_img_display = preprocess_image(os.path.join("Images", ref_name)) # Assuming ref_name is filename
                # img_matches = cv2.drawMatches(processed_image, query_kp, ref_img_display, ref_kp, matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
                # cv2.imshow(f"Matches {os.path.basename(image_path)} vs {ref_name}", img_matches)
                # cv2.waitKey(50)


    if max_match_percentage_overall >= MATCH_THRESHOLD_PERCENT:
        if display_steps: print(f"GUN DETECTED in {image_path} (Max Match: {max_match_percentage_overall*100:.2f}%)")
        return True, img_display if display_steps else original_image_resized
    else:
        if display_steps: print(f"NO GUN detected in {image_path} (Max Match: {max_match_percentage_overall*100:.2f}%)")
        return False, img_display if display_steps else original_image_resized

# --- Load Reference Gun Features ---
def load_reference_features(folder_path="Images", display_steps=False):
    """Loads and processes all images in the reference folder to extract features."""
    reference_features = []
    if not os.path.exists(folder_path):
        print(f"Error: Reference image folder '{folder_path}' not found.")
        return []
        
    print(f"Loading reference gun features from '{folder_path}'...")
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
            image_path = os.path.join(folder_path, filename)
            if display_steps: print(f"Processing reference: {filename}")
            
            processed_image = preprocess_image(image_path)
            if processed_image is None:
                continue

            # For reference images, we assume the whole image (or major part) is the gun
            # So, segmentation might be less critical, or we can use a simpler mask
            # For consistency with the pipeline, let's apply it.
            # However, if reference images are tightly cropped guns, a full mask might be better.
            segmented_mask, _ = segment_by_color(processed_image)
            if np.sum(segmented_mask) == 0: # No segment found
                 if display_steps: print(f" No color segment for reference {filename}, using full mask.")
                 segmented_mask = np.full((IMG_HEIGHT, IMG_WIDTH), 255, dtype=np.uint8)


            morph_mask, _ = apply_morphological_ops(segmented_mask)
            if np.sum(morph_mask) == 0: # No blob after morphology
                 if display_steps: print(f" No morph result for reference {filename}, using full mask.")
                 morph_mask = np.full((IMG_HEIGHT, IMG_WIDTH), 255, dtype=np.uint8)

            kp, des = extract_features(processed_image, morph_mask)
            
            if des is not None and len(des) > 0:
                reference_features.append((filename, kp, des))
                if display_steps: print(f"  Extracted {len(des)} features from {filename}.")
            elif display_steps:
                print(f"  No features extracted from reference {filename}.")

    print(f"Loaded {len(reference_features)} reference gun(s) with features.\n")
    return reference_features

# --- 7. Evaluation ---
def evaluate_system(reference_features_list, test_gun_folder, test_no_gun_folder, display_ind_results=False):
    """Evaluates the system on test images and prints metrics."""
    tp = 0  # True Positives
    fp = 0  # False Positives
    tn = 0  # True Negatives
    fn = 0  # False Negatives

    print(f"Evaluating on GUN images from '{test_gun_folder}'...")
    if not os.path.exists(test_gun_folder):
        print(f"Error: Test gun folder '{test_gun_folder}' not found.")
    else:
        for filename in os.listdir(test_gun_folder):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(test_gun_folder, filename)
                if display_ind_results: print(f"\nTesting GUN image: {filename}")
                is_gun_detected, _ = classify_image(image_path, reference_features_list, display_steps=display_ind_results)
                if is_gun_detected:
                    tp += 1
                else:
                    fn += 1
        
    print(f"\nEvaluating on NO GUN images from '{test_no_gun_folder}'...")
    if not os.path.exists(test_no_gun_folder):
        print(f"Error: Test no-gun folder '{test_no_gun_folder}' not found.")
    else:
        for filename in os.listdir(test_no_gun_folder):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(test_no_gun_folder, filename)
                if display_ind_results: print(f"\nTesting NO GUN image: {filename}")
                is_gun_detected, _ = classify_image(image_path, reference_features_list, display_steps=display_ind_results)
                if is_gun_detected:
                    fp += 1
                else:
                    tn += 1

    print("\n--- Evaluation Results ---")
    print(f"True Positives (TP): {tp}")
    print(f"False Positives (FP): {fp}")
    print(f"True Negatives (TN): {tn}")
    print(f"False Negatives (FN): {fn}")

    total_samples = tp + fp + tn + fn
    if total_samples == 0:
        print("No samples processed. Cannot calculate metrics.")
        return

    accuracy = (tp + tn) / total_samples if total_samples > 0 else 0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0  # True Positive Rate (Recall/Sensitivity)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0

    print(f"Accuracy: {accuracy:.4f}")
    print(f"True Positive Rate (TPR/Recall): {tpr:.4f}")
    print(f"False Positive Rate (FPR): {fpr:.4f}")
    print(f"Precision: {precision:.4f}")
    
    if display_ind_results:
        cv2.destroyAllWindows()


# --- Main Execution ---
if __name__ == "__main__":
    # Create dummy folders and images if they don't exist for a quick test
    # You should replace these with your actual image folders
    base_dir = "." 
    ref_img_dir = os.path.join(base_dir, "Images")
    test_gun_dir = os.path.join(base_dir, "test_gun")
    test_no_gun_dir = os.path.join(base_dir, "test_no gun")

    os.makedirs(ref_img_dir, exist_ok=True)
    os.makedirs(test_gun_dir, exist_ok=True)
    os.makedirs(test_no_gun_dir, exist_ok=True)

    # Example: Create a dummy black image as a "gun" reference if folder is empty
    # This is just for the script to run. Use actual gun images.
    if not os.listdir(ref_img_dir):
        dummy_gun_ref = np.zeros((100, 100, 3), dtype=np.uint8) # Black square
        cv2.rectangle(dummy_gun_ref, (20,40), (80,60), (50,50,50), -1) # Dark grey "gun"
        cv2.imwrite(os.path.join(ref_img_dir, "dummy_ref_gun.png"), dummy_gun_ref)
        print(f"Created a dummy reference gun image in '{ref_img_dir}'. Please replace with actual gun images.")

    if not os.listdir(test_gun_dir):
        dummy_gun_test = np.zeros((100, 100, 3), dtype=np.uint8) # Black square
        cv2.rectangle(dummy_gun_test, (30,45), (70,55), (40,40,40), -1) # Another dark grey "gun"
        cv2.imwrite(os.path.join(test_gun_dir, "dummy_test_gun.png"), dummy_gun_test)
        print(f"Created a dummy test gun image in '{test_gun_dir}'. Please replace.")

    if not os.listdir(test_no_gun_dir):
        dummy_no_gun_test = np.full((100, 100, 3), 200, dtype=np.uint8) # Light grey square
        cv2.imwrite(os.path.join(test_no_gun_dir, "dummy_test_nogun.png"), dummy_no_gun_test)
        print(f"Created a dummy test no-gun image in '{test_no_gun_dir}'. Please replace.")


    # 1. Load reference features (from "Images" folder)
    # Set display_steps=True in load_reference_features for verbose output during loading
    reference_gun_features = load_reference_features(folder_path=ref_img_dir, display_steps=False)

    if not reference_gun_features:
        print("No reference gun features loaded. Evaluation cannot proceed effectively.")
        print("Please ensure you have gun images in the 'Images' folder.")
    else:
        # 2. Evaluate the system
        # Set display_ind_results=True to see visual debugging for each test image
        evaluate_system(reference_gun_features, 
                        test_gun_folder=test_gun_dir, 
                        test_no_gun_folder=test_no_gun_dir,
                        display_ind_results=False) # Set to True for step-by-step visuals

   