import math
from features import get_mode
from feature_validation import validate_cv_feature, validate_cnn_feature



def score_database(query_vector, database_vectors, config):
    mode = get_mode(config)

    if mode == "cv":
        from similarity_CV import calculate_similarity

        validator = validate_cv_feature

        weight_hist = float(config.get("weight_hist", 0.6))
        weight_sift = float(config.get("weight_sift", 0.4))

    else:
        from similarity_CNN import calculate_similarity

        validator = validate_cnn_feature

    validator(query_vector, "query")

    scores = []

    for position, database_feature in enumerate(database_vectors):
        validator(database_feature, f"database[{position}]")

        if mode == "cv":
            _, _, raw_score = calculate_similarity(
                query_vector,
                database_feature,
                weight_hist=weight_hist,
                weight_sift=weight_sift)
        else:
            raw_score = calculate_similarity(query_vector, database_feature)

        score = float(raw_score)
        scores.append(max(0.0, min(1.0, score)))

    return scores
