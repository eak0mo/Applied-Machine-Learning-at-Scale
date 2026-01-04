
import numpy as np
from numba import njit

# Dummy user

@njit
def train_new_user_vector(rating_indices, rating_values, M, m_bias, k):
    """
    Calculates vector for a new user using standard Float64 precision.
    """
    tau_val = 20.0
    tau_eye = np.eye(k) * tau_val


    V = M[rating_indices]
    u_vec_init = np.zeros(k)

    preds = np.dot(V, u_vec_init)
    residuals = rating_values - preds - m_bias[rating_indices]

    count = len(rating_values)
    u_bias = np.sum(residuals) / (count + 1.0)


    A = np.dot(V.T, V) + tau_eye
    target_ratings = rating_values - u_bias - m_bias[rating_indices]
    b = np.dot(V.T, target_ratings)

    u_vec = np.linalg.solve(A, b)

    return u_bias, u_vec


def get_new_user_recs(new_ratings, data_dict, U_global, M_global, m_bias_global,
                      titles, genres, banned_ids, top_n=10, min_reviews=50, bias_scale=0.05):
    """
    Wrapper to train the new user and generate Top/Bottom/Banned lists.
    """

    indices = []
    values = []
    watched_indices = set()

    movie_dict = data_dict['movie_dict']

    for mid, r in new_ratings:
        idx = movie_dict.get(str(mid))
        if idx is not None:
            indices.append(idx)
            values.append(r)
            watched_indices.add(idx)

    if not indices:
        return [], [], []


    indices_arr = np.array(indices, dtype=np.int32)
    values_arr = np.array(values, dtype=np.float64)

    new_ub, new_uv = train_new_user_vector(
        indices_arr,
        values_arr,
        M_global,
        m_bias_global,
        M_global.shape[1]
    )



    scores = np.dot(M_global, new_uv) + new_ub + (m_bias_global * bias_scale)


    candidates = []
    banned_found = []

    indptr = data_dict['train_movie_indptr']
    idx_to_id = {v: k for k, v in movie_dict.items()}

    for m_idx, score in enumerate(scores):
        if m_idx in watched_indices: 
            continue


        m_id = idx_to_id.get(m_idx, "Unknown")
        title = titles[m_idx] if m_idx < len(titles) else "Unknown"
        g_list = genres[m_idx] if m_idx < len(genres) else []


        if m_id in banned_ids:
            banned_found.append((score, m_id, title, g_list))
            continue


        n_reviews = indptr[m_idx+1] - indptr[m_idx]
        if n_reviews < min_reviews: 
            continue

        candidates.append((score, m_id, title, g_list))


    candidates.sort(key=lambda x: x[0], reverse=True)

    top_recs = candidates[:top_n]
    bottom_recs = candidates[-top_n:]

    return top_recs, bottom_recs, banned_found


# with features
@njit
def train_new_user_vector_with_features(rating_indices, rating_values, M, m_bias,
                                        feature_matrix, F, k, lambda_reg=0.5,
                                        gamma=0.2, tau=15):
    """
    Calculates vector for a new user using feature-enhanced model with Float64 precision.

    Args:
        rating_indices: Array of movie indices the user has rated
        rating_values: Array of ratings given by the user
        M: Movie latent factor matrix
        m_bias: Movie bias array
        feature_matrix: Binary feature matrix (n_movies x n_features)
        F: Feature embedding matrix (n_features x k)
        k: Number of latent factors
        lambda_reg: Precision parameter (default: 0.5)
        gamma: Bias regularization (default: 0.2)
        tau: Vector regularization (default: 15)

    Returns:
        u_bias: User bias
        u_vec: User latent vector
    """
    reg_matrix = tau * np.eye(k)

    V = M[rating_indices]
    u_vec_init = np.zeros(k)

    preds = np.dot(V, u_vec_init)
    residuals = rating_values - preds - m_bias[rating_indices]

    count = len(rating_values)
    u_bias = (lambda_reg * np.sum(residuals)) / (lambda_reg * count + gamma)

    res = rating_values - u_bias - m_bias[rating_indices]

    a_u = V.T @ V
    b_u = V.T @ res

    u_vec = np.linalg.solve(lambda_reg * a_u + reg_matrix, lambda_reg * b_u)

    return u_bias, u_vec


def get_new_user_recs_with_features(new_ratings, data_dict, U_global, M_global,
                                    m_bias_global, feature_matrix, F, titles,
                                    genres, banned_ids, top_n=10, min_reviews=50,
                                    bias_scale=0.05, lambda_reg=0.5, gamma=0.2,
                                    tau=15):
    """
    Wrapper to train the new user with features and generate Top/Bottom/Banned lists.

    Args:
        new_ratings: List of (movie_id, rating) tuples
        data_dict: Dictionary containing movie mappings and data
        U_global: User latent factor matrix
        M_global: Movie latent factor matrix
        m_bias_global: Movie bias array
        feature_matrix: Binary feature matrix (n_movies x n_features)
        F: Feature embedding matrix (n_features x k)
        titles: Movie titles list
        genres: Movie genres list
        banned_ids: Set of banned movie IDs
        top_n: Number of top recommendations (default: 10)
        min_reviews: Minimum reviews threshold (default: 50)
        bias_scale: Scaling factor for movie bias (default: 0.05)
        lambda_reg: Precision parameter (default: 0.5)
        gamma: Bias regularization (default: 0.2)
        tau: Vector regularization (default: 15)

    Returns:
        top_recs: Top N recommendations
        bottom_recs: Bottom N recommendations
        banned_found: Banned movies found
    """
    indices = []
    values = []
    watched_indices = set()

    movie_dict = data_dict['movie_dict']

    for mid, r in new_ratings:
        idx = movie_dict.get(str(mid))
        if idx is not None:
            indices.append(idx)
            values.append(r)
            watched_indices.add(idx)

    if not indices:
        return [], [], []

    indices_arr = np.array(indices, dtype=np.int32)
    values_arr = np.array(values, dtype=np.float64)

    new_ub, new_uv = train_new_user_vector_with_features(
        indices_arr,
        values_arr,
        M_global,
        m_bias_global,
        feature_matrix,
        F,
        M_global.shape[1],
        lambda_reg=lambda_reg,
        gamma=gamma,
        tau=tau
    )

    scores = np.dot(M_global, new_uv) + new_ub + (m_bias_global * bias_scale)

    candidates = []
    banned_found = []

    indptr = data_dict['train_movie_indptr']
    idx_to_id = {v: k for k, v in movie_dict.items()}

    for m_idx, score in enumerate(scores):
        if m_idx in watched_indices: 
            continue

        m_id = idx_to_id.get(m_idx, "Unknown")
        title = titles[m_idx] if m_idx < len(titles) else "Unknown"
        g_list = genres[m_idx] if m_idx < len(genres) else []

        if m_id in banned_ids:
            banned_found.append((score, m_id, title, g_list))
            continue

        n_reviews = indptr[m_idx+1] - indptr[m_idx]
        if n_reviews < min_reviews: 
            continue

        candidates.append((score, m_id, title, g_list))

    candidates.sort(key=lambda x: x[0], reverse=True)

    top_recs = candidates[:top_n]
    bottom_recs = candidates[-top_n:]

    return top_recs, bottom_recs, banned_found
