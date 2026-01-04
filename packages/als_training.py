"""
Optimized Alternating Least Squares (ALS) Matrix Factorization.

This module provides highly optimized ALS training with:
- Numba JIT compilation with fastmath and caching
- Precomputed regularization matrices
- Combined metric calculation
- Configurable metric evaluation frequency
"""

import numpy as np
from numba import njit, prange

import data_loader
 
plot_dir = data_loader.plot_dir
model_dir = data_loader.model_dir

# without features
@njit(fastmath=True)
def predict_rating(user_idx, movie_idx, user_bias, movie_bias, U, M):
    """
    Predict a single rating for a user-movie pair.

    Args:
        user_idx: User index
        movie_idx: Movie index
        user_bias: User bias array
        movie_bias: Movie bias array
        U: User latent factor matrix
        M: Movie latent factor matrix

    Returns:
        Predicted rating
    """
    return (user_bias[user_idx] + movie_bias[movie_idx] +
            np.dot(U[user_idx], M[movie_idx]))


@njit(parallel=True, fastmath=True)
def update_user_biases(user_indptr, user_indices, user_data, movie_bias,
                       U, M, n_users, lambda_reg, gamma):
    """
    Update all user biases using CSR format.

    Args:
        user_indptr: CSR indptr for users
        user_indices: CSR indices (movie IDs)
        user_data: CSR data (ratings)
        movie_bias: Movie bias array
        U: User latent factor matrix
        M: Movie latent factor matrix
        n_users: Number of users
        lambda_reg: Precision parameter
        gamma: Bias regularization parameter

    Returns:
        Updated user bias array
    """
    user_bias = np.zeros(n_users)

    for u in prange(n_users):
        start = user_indptr[u]
        end = user_indptr[u + 1]

        if start == end:
            continue

        bias_sum = 0.0
        count = end - start

        m = user_indices[start:end]
        r = user_data[start:end]
        predictions = np.dot(M[m], U[u]) + movie_bias[m]
        bias_sum = np.sum(r - predictions)

        user_bias[u] = (lambda_reg * bias_sum) / (lambda_reg * count + gamma)

    return user_bias


@njit(parallel=True, fastmath=True)
def update_user_vectors(user_indptr, user_indices, user_data, user_bias,
                        movie_bias, M, n_users, k, lambda_reg, reg_matrix):
    """
    Update all user latent vectors using CSR format.

    Args:
        user_indptr: CSR indptr for users
        user_indices: CSR indices (movie IDs)
        user_data: CSR data (ratings)
        user_bias: User bias array
        movie_bias: Movie bias array
        M: Movie latent factor matrix
        n_users: Number of users
        k: Number of latent factors
        lambda_reg: Precision parameter
        reg_matrix: Precomputed regularization matrix (tau * I)

    Returns:
        Updated user latent factor matrix
    """
    U = np.zeros((n_users, k))

    for u in prange(n_users):
        start = user_indptr[u]
        end = user_indptr[u + 1]

        if start == end:
            continue

        a_u = np.zeros((k, k))
        b_u = np.zeros(k)

        m = user_indices[start:end]
        r = user_data[start:end]
        V_m = M[m]  # Shape: (count, k)
        res = r - user_bias[u] - movie_bias[m]
        a_u = V_m.T @ V_m  # Shape: (k, k)
        b_u = V_m.T @ res

        U[u] = np.linalg.solve(lambda_reg * a_u + reg_matrix,
                               lambda_reg * b_u)

    return U


@njit(parallel=True, fastmath=True)
def update_movie_biases(movie_indptr, movie_indices, movie_data, user_bias,
                        U, M, n_movies, lambda_reg, gamma):
    """
    Update all movie biases using CSR format.

    Args:
        movie_indptr: CSR indptr for movies
        movie_indices: CSR indices (user IDs)
        movie_data: CSR data (ratings)
        user_bias: User bias array
        U: User latent factor matrix
        M: Movie latent factor matrix
        n_movies: Number of movies
        lambda_reg: Precision parameter
        gamma: Bias regularization parameter

    Returns:
        Updated movie bias array
    """
    movie_bias = np.zeros(n_movies)

    for m in prange(n_movies):
        start = movie_indptr[m]
        end = movie_indptr[m + 1]

        if start == end:
            continue

        bias_sum = 0.0
        count = end - start

        u = movie_indices[start:end]
        r = movie_data[start:end]
        predictions = np.dot(U[u], M[m]) + user_bias[u]
        bias_sum = np.sum(r - predictions)

        movie_bias[m] = (lambda_reg * bias_sum) / (lambda_reg * count + gamma)

    return movie_bias


@njit(parallel=True, fastmath=True)
def update_movie_vectors(movie_indptr, movie_indices, movie_data, user_bias,
                         movie_bias, U, n_movies, k, lambda_reg, reg_matrix):
    """
    Update all movie latent vectors using CSR format.

    Args:
        movie_indptr: CSR indptr for movies
        movie_indices: CSR indices (user IDs)
        movie_data: CSR data (ratings)
        user_bias: User bias array
        movie_bias: Movie bias array
        U: User latent factor matrix
        n_movies: Number of movies
        k: Number of latent factors
        lambda_reg: Precision parameter
        reg_matrix: Precomputed regularization matrix (tau * I)

    Returns:
        Updated movie latent factor matrix
    """
    M = np.zeros((n_movies, k))

    for m in prange(n_movies):
        start = movie_indptr[m]
        end = movie_indptr[m + 1]

        if start == end:
            continue

        a_m = np.zeros((k, k))
        b_m = np.zeros(k)

        u = movie_indices[start:end]
        r = movie_data[start:end]
        U_m = U[u]  # Shape: (count, k)
        res = r - user_bias[u] - movie_bias[m]
        a_m = U_m.T @ U_m  # Shape: (k, k)
        b_m = U_m.T @ res

        M[m] = np.linalg.solve(lambda_reg * a_m + reg_matrix,
                               lambda_reg * b_m)

    return M


@njit(parallel=True, fastmath=True)
def calculate_metrics_combined(user_indptr, user_indices, user_data,
                               user_bias, movie_bias, U, M, n_users,
                               lambda_reg, gamma, tau):
    """
    Calculate both RMSE and loss in a single pass through the data.

    Args:
        user_indptr: CSR indptr for users
        user_indices: CSR indices (movie IDs)
        user_data: CSR data (ratings)
        user_bias: User bias array
        movie_bias: Movie bias array
        U: User latent factor matrix
        M: Movie latent factor matrix
        n_users: Number of users
        lambda_reg: Precision parameter
        gamma: Bias regularization parameter
        tau: Vector regularization parameter

    Returns:
        Tuple of (rmse, loss)
    """
    sse = 0.0
    count = 0

    for u in prange(n_users):
        start = user_indptr[u]
        end = user_indptr[u + 1]
        local_error = 0.0

        m = user_indices[start:end]
        r = user_data[start:end]
        pred = user_bias[u] + movie_bias[m] + np.dot(M[m], U[u])
        local_error = np.sum((r - pred) ** 2)

        sse += local_error
        count += (end - start)

    rmse = np.sqrt(sse / count) if count > 0 else 0.0

    reg_bias = 0.5 * gamma * (np.sum(user_bias**2) + np.sum(movie_bias**2))
    reg_vectors = 0.5 * tau * (np.sum(U**2) + np.sum(M**2))
    loss = (0.5 * lambda_reg * sse) + reg_bias + reg_vectors

    return rmse, loss


def train_als(train_user_indptr, train_user_indices, train_user_data,
              train_movie_indptr, train_movie_indices, train_movie_data,
              test_user_indptr, test_user_indices, test_user_data,
              test_movie_indptr, test_movie_indices, test_movie_data,
              n_users, n_movies, k=10, lambda_reg=0.5, gamma=0.2, tau=15,
              n_epochs=10, eval_every=1):
    """
    Train ALS model using CSR format data with optimizations.

    Args:
        train_user_indptr: Training CSR indptr for users
        train_user_indices: Training CSR indices (movie IDs)
        train_user_data: Training CSR data (ratings)
        train_movie_indptr: Training CSR indptr for movies
        train_movie_indices: Training CSR indices (user IDs)
        train_movie_data: Training CSR data (ratings)
        test_user_indptr: Test CSR indptr for users
        test_user_indices: Test CSR indices (movie IDs)
        test_user_data: Test CSR data (ratings)
        test_movie_indptr: Test CSR indptr for movies
        test_movie_indices: Test CSR indices (user IDs)
        test_movie_data: Test CSR data (ratings)
        n_users: Number of users
        n_movies: Number of movies
        k: Number of latent factors (default: 10)
        lambda_reg: Precision parameter (default: 0.5)
        gamma: Bias regularization (default: 0.2)
        tau: Vector regularization (default: 15)
        n_epochs: Number of training epochs (default: 10)
        eval_every: Evaluate metrics every N epochs (default: 1)

    Returns:
        Dictionary containing:
            - user_bias, movie_bias: Trained bias arrays
            - U, M: Trained latent factor matrices
            - history: Training history with RMSE and loss
    """
    user_bias = np.zeros(n_users)
    movie_bias = np.zeros(n_movies)

    U = np.random.normal(0, 1/np.sqrt(k), (n_users, k))
    M = np.random.normal(0, 1/np.sqrt(k), (n_movies, k))

    reg_matrix = tau * np.eye(k)

    history = {
        'train_rmse': [],
        'test_rmse': [],
        'train_loss': [],
        'test_loss': [],
        'epochs': []
    }

    print("Starting ALS training (optimized)...")
    print("=" * 70)

    for epoch in range(n_epochs):
        user_bias = update_user_biases(
            train_user_indptr, train_user_indices, train_user_data,
            movie_bias, U, M, n_users, lambda_reg, gamma
        )

        U = update_user_vectors(
            train_user_indptr, train_user_indices, train_user_data,
            user_bias, movie_bias, M, n_users, k, lambda_reg, reg_matrix
        )

        movie_bias = update_movie_biases(
            train_movie_indptr, train_movie_indices, train_movie_data,
            user_bias, U, M, n_movies, lambda_reg, gamma
        )

        M = update_movie_vectors(
            train_movie_indptr, train_movie_indices, train_movie_data,
            user_bias, movie_bias, U, n_movies, k, lambda_reg, reg_matrix
        )

        should_eval = ((epoch + 1) % eval_every == 0 or
                      epoch == 0 or
                      epoch == n_epochs - 1)

        if should_eval:
            train_rmse, train_loss = calculate_metrics_combined(
                train_user_indptr, train_user_indices, train_user_data,
                user_bias, movie_bias, U, M, n_users, lambda_reg, gamma, tau
            )

            test_rmse, test_loss = calculate_metrics_combined(
                test_user_indptr, test_user_indices, test_user_data,
                user_bias, movie_bias, U, M, n_users, lambda_reg, gamma, tau
            )

            history['train_rmse'].append(train_rmse)
            history['test_rmse'].append(test_rmse)
            history['train_loss'].append(train_loss)
            history['test_loss'].append(test_loss)
            history['epochs'].append(epoch + 1)

            print(f"Epoch {epoch+1:2d}/{n_epochs} | "
                  f"Train RMSE: {train_rmse:.5f}, "
                  f"Test RMSE: {test_rmse:.5f} | "
                  f"Train Loss: {train_loss:.2f}, "
                  f"Test Loss: {test_loss:.2f}")

    print("=" * 70)
    print("Training complete.")

    return {
        'user_bias': user_bias,
        'movie_bias': movie_bias,
        'U': U,
        'M': M,
        'history': history
    }



# with features
# @title Optimized with features final

"""
Optimized ALS Matrix Factorization with Feature Vectors (Genres).

This module extends ALS training to incorporate side information (features)
following the mathematical formulation with feature embeddings.
"""

@njit(parallel=True, fastmath=True)
def update_movie_vectors_with_features(movie_indptr, movie_indices,
                                       movie_data, user_bias, movie_bias, U,
                                       n_movies, k, lambda_reg, reg_matrix,
                                       feature_matrix, F):
    """
    Update movie latent vectors with feature information.

    Args:
        movie_indptr: CSR indptr for movies
        movie_indices: CSR indices (user IDs)
        movie_data: CSR data (ratings)
        user_bias: User bias array
        movie_bias: Movie bias array
        U: User latent factor matrix
        n_movies: Number of movies
        k: Number of latent factors
        lambda_reg: Precision parameter
        reg_matrix: Precomputed tau * I
        feature_matrix: Binary feature matrix (n_movies x n_features)
        F: Feature embedding matrix (n_features x k)

    Returns:
        Updated movie latent factor matrix
    """
    M = np.zeros((n_movies, k))

    for n in prange(n_movies):
        start = movie_indptr[n]
        end = movie_indptr[n + 1]

        if start == end:
            continue

        u = movie_indices[start:end]
        r = movie_data[start:end]
        U_m = U[u]
        res = r - user_bias[u] - movie_bias[n]

        left = U_m.T @ U_m
        right_ratings = U_m.T @ res

        F_n = np.sum(feature_matrix[n])
        sqrt_F_n = np.sqrt(F_n)

        feature_vec = feature_matrix[n]
        feature_contribution = np.zeros(k)
        feature_contribution = np.dot(feature_vec, F)

        tau_val = reg_matrix[0, 0]
        right_features = (tau_val / sqrt_F_n) * feature_contribution

        total_right = lambda_reg * right_ratings + right_features

        M[n] = np.linalg.solve(lambda_reg * left + reg_matrix, total_right)

    return M


def update_feature_vectors(M, feature_matrix, F, n_features):
    """
    Update feature embedding vectors.

    Args:
        M: Movie latent factor matrix (n_movies x k)
        feature_matrix: Binary feature matrix (n_movies x n_features)
        F: Current feature embedding matrix (n_features x k)
        n_features: Number of features

    Returns:
        Updated feature embedding matrix
    """
    F_new = np.zeros_like(F)

    for i in range(n_features):
        indices = np.where(feature_matrix[:, i] > 0)[0]

        if len(indices) == 0:
            F_new[i] = F[i]
            continue

        feature_counts = np.sum(feature_matrix[indices], axis=1)
        sqrt_feature_counts = np.sqrt(feature_counts)

        numerator = np.zeros(F.shape[1])

        for idx, n in enumerate(indices):
            F_n = feature_counts[idx] 
            sqrt_F_n = sqrt_feature_counts[idx]

            other_features_sum = np.zeros(F.shape[1])
            for j in range(n_features):
                if j != i and feature_matrix[n, j] > 0:
                    other_features_sum += F[j]

            term = (1.0 / sqrt_F_n) * (M[n] - (1.0 / sqrt_F_n) *
                                       other_features_sum)
            numerator += term

        denominator = np.sum(1.0 / sqrt_feature_counts) + 1.0

        F_new[i] = numerator / denominator

    return F_new


@njit(parallel=True, fastmath=True)
def calculate_metrics_with_features(user_indptr, user_indices, user_data,
                                    user_bias, movie_bias, U, M, n_users,
                                    lambda_reg, gamma, tau, feature_matrix,
                                    F):
    """
    Calculate RMSE and loss with feature regularization.

    Following loss function (1).

    Returns:
        Tuple of (rmse, loss)
    """
    sse = 0.0
    count = 0

    for u in prange(n_users):
        start = user_indptr[u]
        end = user_indptr[u + 1]

        m = user_indices[start:end]
        r = user_data[start:end]
        pred = user_bias[u] + movie_bias[m] + np.dot(M[m], U[u])
        sse += np.sum((r - pred) ** 2)
        count += (end - start)

    rmse = np.sqrt(sse / count) if count > 0 else 0.0

    reg_bias = 0.5 * gamma * (np.sum(user_bias**2) + np.sum(movie_bias**2))
    reg_users = 0.5 * tau * np.sum(U**2)

    reg_movies = 0.0
    n_movies = M.shape[0]
    for n in range(n_movies):
        F_n = np.sum(feature_matrix[n])
        sqrt_F_n = np.sqrt(F_n)

        feature_sum = np.zeros(M.shape[1])
        for i in range(feature_matrix.shape[1]):
            if feature_matrix[n, i] > 0:
                feature_sum += F[i]

        diff = M[n] - (1.0 / sqrt_F_n) * feature_sum
        reg_movies += np.dot(diff, diff)

    reg_movies = 0.5 * tau * reg_movies

    reg_features = 0.5 * tau * np.sum(F**2)

    loss = (0.5 * lambda_reg * sse + reg_bias + reg_users +
            reg_movies + reg_features)

    return rmse, loss


def train_als_with_features(train_user_indptr, train_user_indices,
                            train_user_data, train_movie_indptr,
                            train_movie_indices, train_movie_data,
                            test_user_indptr, test_user_indices,
                            test_user_data, test_movie_indptr,
                            test_movie_indices, test_movie_data,
                            feature_matrix, n_users, n_movies, n_features,
                            k=10, lambda_reg=0.5, gamma=0.2, tau=15,
                            n_epochs=10, eval_every=1):
    """
    Train ALS model with feature vectors.

    Args:
        All CSR data parameters
        feature_matrix: Binary feature matrix (n_movies x n_features)
        n_users: Number of users
        n_movies: Number of movies
        n_features: Number of features
        k: Number of latent factors (default: 10)
        lambda_reg: Precision parameter (default: 0.5)
        gamma: Bias regularization (default: 0.2)
        tau: Vector regularization (default: 15)
        n_epochs: Number of training epochs (default: 10)
        eval_every: Evaluate metrics every N epochs (default: 1)

    Returns:
        Dictionary containing trained parameters and history
    """
    user_bias = np.zeros(n_users)
    movie_bias = np.zeros(n_movies)

    U = np.random.normal(0, 1/np.sqrt(k), (n_users, k))
    M = np.random.normal(0, 1/np.sqrt(k), (n_movies, k))
    F = np.random.normal(0, 1/np.sqrt(k), (n_features, k))

    reg_matrix = tau * np.eye(k)

    history = {
        'train_rmse': [],
        'test_rmse': [],
        'train_loss': [],
        'test_loss': [],
        'epochs': []
    }

    print("Starting ALS training with features...")
    print("=" * 70)
    print(f"Features: {n_features}, k: {k}, lambda: {lambda_reg}, "
          f"gamma: {gamma}, tau: {tau}")
    print("=" * 70)

    for epoch in range(n_epochs):
        user_bias = update_user_biases(
            train_user_indptr, train_user_indices, train_user_data,
            movie_bias, U, M, n_users, lambda_reg, gamma
        )

        U = update_user_vectors(
            train_user_indptr, train_user_indices, train_user_data,
            user_bias, movie_bias, M, n_users, k, lambda_reg, reg_matrix
        )

        movie_bias = update_movie_biases(
            train_movie_indptr, train_movie_indices, train_movie_data,
            user_bias, U, M, n_movies, lambda_reg, gamma
        )

        M = update_movie_vectors_with_features(
            train_movie_indptr, train_movie_indices, train_movie_data,
            user_bias, movie_bias, U, n_movies, k, lambda_reg, reg_matrix,
            feature_matrix, F
        )

        F = update_feature_vectors(M, feature_matrix, F, n_features)

        should_eval = ((epoch + 1) % eval_every == 0 or
                       epoch == 0 or
                       epoch == n_epochs - 1)

        if should_eval:
            train_rmse, train_loss = calculate_metrics_with_features(
                train_user_indptr, train_user_indices, train_user_data,
                user_bias, movie_bias, U, M, n_users, lambda_reg, gamma,
                tau, feature_matrix, F
            )

            test_rmse, test_loss = calculate_metrics_with_features(
                test_user_indptr, test_user_indices, test_user_data,
                user_bias, movie_bias, U, M, n_users, lambda_reg, gamma,
                tau, feature_matrix, F
            )

            history['train_rmse'].append(train_rmse)
            history['test_rmse'].append(test_rmse)
            history['train_loss'].append(train_loss)
            history['test_loss'].append(test_loss)
            history['epochs'].append(epoch + 1)

            print(f"Epoch {epoch+1:2d}/{n_epochs} | "
                  f"Train RMSE: {train_rmse:.5f}, "
                  f"Test RMSE: {test_rmse:.5f} | "
                  f"Train Loss: {train_loss:.2f}, "
                  f"Test Loss: {test_loss:.2f}")

    print("=" * 70)
    print("Training complete.")

    return {
        'user_bias': user_bias,
        'movie_bias': movie_bias,
        'U': U,
        'M': M,
        'F': F,
        'history': history
    }


# saving models
def save_model(user_bias, movie_bias, U, M, filepath='als_model.npz'):
    """
    Save trained ALS model parameters to disk.

    Args:
        user_bias: User bias array
        movie_bias: Movie bias array
        U: User latent factor matrix
        M: Movie latent factor matrix
        filepath: Path to save the model (default: 'als_model.npz')
    """
    np.savez_compressed(
        model_dir+filepath,
        user_bias=user_bias,
        movie_bias=movie_bias,
        U=U,
        M=M
    )
    print(f"Model saved to '{filepath}'")


def load_model(filepath='als_model.npz'):
    """
    Load trained ALS model parameters from disk.

    Args:
        filepath: Path to the saved model (default: 'als_model.npz')

    Returns:
        Dictionary containing:
            - user_bias: User bias array
            - movie_bias: Movie bias array
            - U: User latent factor matrix
            - M: Movie latent factor matrix
    """
    data = np.load(model_dir+filepath)

    model = {
        'user_bias': data['user_bias'],
        'movie_bias': data['movie_bias'],
        'U': data['U'],
        'M': data['M']
    }

    print(f"Model loaded from '{filepath}'")
    print(f"  - U shape: {model['U'].shape}")
    print(f"  - M shape: {model['M'].shape}")
    print(f"  - user_bias shape: {model['user_bias'].shape}")
    print(f"  - movie_bias shape: {model['movie_bias'].shape}")

    return model

def save_fmodel(user_bias, movie_bias, U, M, F, filepath='als_model.npz'):
    """
    Save trained ALS model parameters to disk.

    Args:
        user_bias: User bias array
        movie_bias: Movie bias array
        U: User latent factor matrix
        M: Movie latent factor matrix
        F: Feature embedding matrix
        filepath: Path to save the model (default: 'als_model.npz')
    """
    np.savez_compressed(
        model_dir+filepath,
        user_bias=user_bias,
        movie_bias=movie_bias,
        U=U,
        M=M,
        F=F
    )
    print(f"Model saved to '{filepath}'")


def load_fmodel(filepath='als_model.npz'):
    """
    Load trained ALS model parameters from disk.

    Args:
        filepath: Path to the saved model (default: 'als_model.npz')

    Returns:
        Dictionary containing:
            - user_bias: User bias array
            - movie_bias: Movie bias array
            - U: User latent factor matrix
            - M: Movie latent factor matrix
            - F: Feature embedding matrix
    """
    data = np.load(model_dir+filepath)

    model = {
        'user_bias': data['user_bias'],
        'movie_bias': data['movie_bias'],
        'U': data['U'],
        'M': data['M'],
        'F': data['F']
    }

    print(f"Model loaded from '{filepath}'")
    print(f"  - U shape: {model['U'].shape}")
    print(f"  - M shape: {model['M'].shape}")
    print(f"  - F shape: {model['F'].shape}")
    print(f"  - user_bias shape: {model['user_bias'].shape}")
    print(f"  - movie_bias shape: {model['movie_bias'].shape}")

    return model