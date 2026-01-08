import cv2
import numpy as np
import os

# --- CONFIGURATION ---
CONFIG_PATH = "model_data/crop_weed.cfg"
WEIGHTS_PATH = "model_data/crop_weed_detection.weights"
EXTRACTED_DIR = "extracted_data"  # The folder created by prepare_dataset.py

# Load the YOLO network
print("[INFO] Loading YOLO for feature extraction...")
net = cv2.dnn.readNetFromDarknet(CONFIG_PATH, WEIGHTS_PATH)
# Set backend to CPU (standard for OpenCV DNN)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

def get_feature_vector(img_path):
    img = cv2.imread(img_path)
    if img is None: return None
    
    # Preprocess image for YOLO (Standard 416x416)
    blob = cv2.dnn.blobFromImage(img, 1/255.0, (416, 416), (0,0,0), True, crop=False)
    net.setInput(blob)
    
    # We want a layer deep in the network but before the final output
    # For most YOLO configs, getting the output of a high-level layer works best
    layer_names = net.getLayerNames()
    # Attempt to get the output of the layer before the yolo heads
    try:
        last_layer = layer_names[net.getUnconnectedOutLayers()[0] - 2]
    except:
        last_layer = layer_names[-5]
        
    features = net.forward(last_layer)
    
    # Flatten the features into a single 1D vector (Global Average Pooling)
    # This turns complex image data into a 'signature' the ML models can read
    feature_vector = np.mean(features, axis=(2, 3)).flatten()
    return feature_vector

def process_all_images():
    X = []
    y = []
    classes = ['crop', 'weed']
    
    for label, cls_name in enumerate(classes):
        folder_path = os.path.join(EXTRACTED_DIR, cls_name)
        if not os.path.exists(folder_path): continue
        
        print(f"Extracting features from {cls_name} folder...")
        files = os.listdir(folder_path)
        for i, filename in enumerate(files):
            feat = get_feature_vector(os.path.join(folder_path, filename))
            if feat is not None:
                X.append(feat)
                y.append(label)
            
            if i % 50 == 0:
                print(f"  Processed {i}/{len(files)} images...")

    X = np.array(X)
    y = np.array(y)
    
    # Save the data so we don't have to run extraction again
    np.save("X_features.npy", X)
    np.save("y_labels.npy", y)
    print(f"\n[SUCCESS] Extracted features from {len(X)} images.")
    print("Files saved as X_features.npy and y_labels.npy")

if __name__ == "__main__":
    process_all_images()