import numpy as np

def calculate_similarity(query_feat, db_feat):
    vec1 = query_feat['dl_feature']
    vec2 = db_feat['dl_feature']
    
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
        
    cosine_sim = dot_product / (norm1 * norm2)
    
    score = (cosine_sim + 1.0) / 2.0
    
    return score