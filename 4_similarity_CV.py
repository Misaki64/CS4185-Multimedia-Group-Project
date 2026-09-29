import cv2
import numpy as np

def compare_hist(hist1, hist2):
    # distance = cv2.compareHist(
    #     hist1.astype(np.float32),
    #     hist2.astype(np.float32),
    #     cv2.HISTCMP_BHATTACHARYYA
    # )

    # score = 1.0 - distance

    # return max(0.0, min(1.0, score))

    score = cv2.compareHist(hist1, hist2, cv2.HISTCMP_INTERSECT)
    return score

def compare_sift(sift1, sift2):
    desc1, pts1, num1 = sift1['descriptors'], sift1['pts'], sift1['num_kp']
    desc2, pts2, num2 = sift2['descriptors'], sift2['pts'], sift2['num_kp']

    if desc1 is None or desc2 is None or num1 < 4 or num2 < 4:
        return 0.0

    min_kp = min(num1, num2)
    
    bf = cv2.BFMatcher(cv2.NORM_L2)
    try:
        matches = bf.knnMatch(desc1, desc2, k=2)
    except cv2.error:
        return 0.0

    good_matches = []
    for pair in matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

    if len(good_matches) < 4:
        return 0.0

    src_pts = np.float32([pts1[m.queryIdx] for m in good_matches])
    dst_pts = np.float32([pts2[m.trainIdx] for m in good_matches])

    try:
        homography, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    except cv2.error:
        return 0.0

    if mask is None:
        return 0.0

    inliers = int(mask.ravel().sum())

    # ==================================================
    # 🚨 终极得分公式 (解决你的“差异极大”问题)
    # 逻辑：内点数量 / 两张图中最少的关键点数量
    # 比如：花只有30个点，匹配了6个内点。占比 6/30 = 20%。
    # 假设我们认为 10% 的内点占比就已经是“极度相似”了，我们就乘以 10.0 进行放大。
    # 这样，无论是复杂的马，还是简单的花，都在同一个比例尺下竞争！
    # ==================================================
    expected_ratio = inliers / float(min_kp)
    score = expected_ratio * 10.0

    return min(score, 1.0)



"""
def compare_sift(sift1, sift2):
    keypoints1 = sift1['keypoints']
    keypoints2 = sift2['keypoints']

    desc1 = sift1['descriptors']
    desc2 = sift2['descriptors']

    if desc1 is None or desc2 is None:
        return 0.0

    if len(desc1) < 2 or len(desc2) < 2:
        return 0.0

    bf = cv2.BFMatcher(cv2.NORM_L2)

    try:
        matches = bf.knnMatch(desc1, desc2, k=2)
    except cv2.error:
        return 0.0

    good_matches = []

    for pair in matches:
        if pair in matches:
            if len(pair) != 2:
                continue

            m, n = pair

            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

    if len(good_matches) < 4:
        return 0.0

    src_pts = np.float32([keypoints1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([keypoints2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    try:
        homography, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    except cv2.error:
        return 0.0

    if mask is None:
        return 0.0

    inliers = int(mask.ravel().sum())

    
    if inliers < 6:
        return 0.0

    inlier_ratio = inliers / float(len(good_matches))

    quantity_score = min(inliers / 15.0, 1.0)

    score = inlier_ratio * quantity_score
    

    score = inliers / float(len(good_matches))

    return min(score, 1.0)

    
    for match_pair in matches:
        if len(match_pair) == 2:
            m, n =match_pair
            if m.distance < 0.80 * n.distance:
                good_matches += 1

    return good_matches
    
"""

def calculate_similarity(query_feat, db_feat, weight_hist=0.6, weight_sift=0.4):
    hist_score = compare_hist(query_feat['hist'], db_feat['hist'])
    sift_score = compare_sift(query_feat['sift'], db_feat['sift'])

    final_score = (weight_hist * hist_score) + (weight_sift * sift_score)

    return hist_score, sift_score, final_score