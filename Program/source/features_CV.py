import cv2
import numpy as np

from project_paths import DEFAULT_QUERY_DIRECTORY

def extract_color_hist(img_bgr):
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist(
        [img_hsv],
        [0, 1, 2],
        None,
        [16, 16, 4],
        [0, 180, 0, 256, 0, 256]
    )

    cv2.normalize(hist, hist, alpha=1, beta=0, norm_type=cv2.NORM_L1)

    return hist.flatten().astype(np.float32)


def extract_sift_features(img_bgr):
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    sift = cv2.SIFT_create()
    
    keypoints, descriptors = sift.detectAndCompute(img_gray, None)
    
    if descriptors is None:
        #return np.empty((0, 128), dtype=np.float32)
        return {'descriptors': None,
                'pts': None,
                'num_kp': 0
        }

    pts = np.float32([kp.pt for kp in keypoints]).reshape(-1, 1, 2)
        
    return {
        'descriptors': descriptors.astype(np.float32),
        'pts': pts,
        'num_kp': len(keypoints)
    }


def extract_features(img_bgr):
    if img_bgr is None:
        return None

    color_feature = extract_color_hist(img_bgr)
    sift_feature = extract_sift_features(img_bgr)
    
    feature_dict = {
        'hist': color_feature,
        'sift': sift_feature
    }
    
    return feature_dict

if __name__ == "__main__":

    test_img_path = DEFAULT_QUERY_DIRECTORY / "beach.jpg"

    img = cv2.imread(str(test_img_path))

    if img is not None:

        print(f"--- Now extracting features from {test_img_path} ---")

        features = extract_features(img)

        print("Extracted successfully")

        print("1. Spatial HSV histogram dimensions:", features['hist'].shape)

        descriptors = features['sift']['descriptors']
        descriptor_shape = None if descriptors is None else descriptors.shape
        print("2. SIFT descriptor dimensions:", descriptor_shape)
        print("3. SIFT keypoint count:", features['sift']['num_kp'])

    else:

        print("Failed to load the test image.")
