"""
to fill
"""

import os
import csv
import numpy as np


plot_dir = "/content/drive/MyDrive/Colab Notebooks/aai/plots/"
model_dir = "/content/drive/MyDrive/Colab Notebooks/aai/models/"

#setting current location in google colab
def set_dataset_folder(dataset_type):
    """
    Changes the working directory to the specified dataset location in Google Colab

    Args:
        dataset_type (str): 'large' for 32m, 'small' for latest-small.

    Returns:
        str: The path to the current directory.
    """
    dataset_paths = {
        'large': "/content/drive/MyDrive/Colab Notebooks/aai/data/ml-32m/",
        'small': "/content/drive/MyDrive/Colab Notebooks/aai/data/ml-latest-small/"
    }

    if dataset_type not in dataset_paths:
        raise ValueError(f"Invalid dataset_type. Choose from: {list(dataset_paths.keys())}")

    target_path = dataset_paths[dataset_type]

    try:
        os.chdir(target_path)
        print(f"Current directory now: {target_path}")
    except FileNotFoundError:
        print(f"Error: The directory {target_path} does not exist.")

    return target_path


## loading CSR of movies and ratings
def load_ratings_to_csr(filepath, split_ratio=0.9,
                        random_seed=42):
    """
    Load ratings CSV and convert to CSR format with train/test split.

    Args:
        filepath: Path to the ratings CSV file
        split_ratio: Ratio for train split (default: 0.9)
        random_seed: Random seed for reproducibility (default: 42)

    Returns:
        Dictionary containing:
            - train_user_indptr, train_user_indices, train_user_data
            - train_movie_indptr, train_movie_indices, train_movie_data
            - test_user_indptr, test_user_indices, test_user_data
            - test_movie_indptr, test_movie_indices, test_movie_data
            - user_dict, inv_user_dict (ID mappings)
            - movie_dict, inv_movie_dict (ID mappings)
            - n_users, n_movies (counts)
    """
    np.random.seed(random_seed)

    users = []
    movies = []
    ratings = []

    with open(filepath, 'r') as f:
        reader = csv.reader(f)
        next(reader)

        for row in reader:
            users.append(row[0])
            movies.append(row[1])
            ratings.append(float(row[2]))

    user_ids = np.array(users)
    movie_ids = np.array(movies)
    ratings = np.array(ratings, dtype=np.float64)

    unique_users, user_indices = np.unique(user_ids, return_inverse=True)
    unique_movies, movie_indices = np.unique(movie_ids, return_inverse=True)

    user_indices = user_indices.astype(np.int32)
    movie_indices = movie_indices.astype(np.int32)

    n_users = len(unique_users)
    n_movies = len(unique_movies)

    user_dict = {str(uid): idx for idx, uid in enumerate(unique_users)}
    inv_user_dict = {idx: str(uid) for idx, uid in enumerate(unique_users)}
    movie_dict = {str(mid): idx for idx, mid in enumerate(unique_movies)}
    inv_movie_dict = {idx: str(mid) for idx, mid in enumerate(unique_movies)}

    random_vals = np.random.random(len(ratings))
    train_mask = random_vals < split_ratio
    test_mask = ~train_mask

    train_user_indptr, train_user_indices, train_user_data = convert_to_csr(
        user_indices[train_mask],
        movie_indices[train_mask],
        ratings[train_mask],
        n_users
    )

    train_movie_indptr, train_movie_indices, train_movie_data = convert_to_csr(
        movie_indices[train_mask],
        user_indices[train_mask],
        ratings[train_mask],
        n_movies
    )

    test_user_indptr, test_user_indices, test_user_data = convert_to_csr(
        user_indices[test_mask],
        movie_indices[test_mask],
        ratings[test_mask],
        n_users
    )

    test_movie_indptr, test_movie_indices, test_movie_data = convert_to_csr(
        movie_indices[test_mask],
        user_indices[test_mask],
        ratings[test_mask],
        n_movies
    )

    return {
        # Train CSR data
        'train_user_indptr': train_user_indptr,
        'train_user_indices': train_user_indices,
        'train_user_data': train_user_data,
        'train_movie_indptr': train_movie_indptr,
        'train_movie_indices': train_movie_indices,
        'train_movie_data': train_movie_data,
        # Test CSR data
        'test_user_indptr': test_user_indptr,
        'test_user_indices': test_user_indices,
        'test_user_data': test_user_data,
        'test_movie_indptr': test_movie_indptr,
        'test_movie_indices': test_movie_indices,
        'test_movie_data': test_movie_data,
        # Mappings and counts
        'user_dict': user_dict,
        'inv_user_dict': inv_user_dict,
        'movie_dict': movie_dict,
        'inv_movie_dict': inv_movie_dict,
        'n_users': n_users,
        'n_movies': n_movies
    }


def convert_to_csr(row_indices, col_indices, data, num_rows):
    """
    Convert coordinate format to CSR format.

    Args:
        row_indices: Row indices in coordinate format
        col_indices: Column indices in coordinate format
        data: Data values in coordinate format
        num_rows: Total number of rows

    Returns:
        Tuple of (indptr, indices, data) for CSR format
    """
    sort_idx = np.lexsort((col_indices, row_indices))
    row_indices = row_indices[sort_idx]
    col_indices = col_indices[sort_idx]
    data = data[sort_idx]

    indptr = np.zeros(num_rows + 1, dtype=np.int32)
    np.cumsum(np.bincount(row_indices, minlength=num_rows), out=indptr[1:])

    return indptr, col_indices.astype(np.int32), data.astype(np.float64)


def get_user_ratings(user_indptr, user_indices, user_data, user_idx):
    """
    Get all ratings for a specific user using CSR format.

    Args:
        user_indptr: User indptr array
        user_indices: User indices array (movie IDs)
        user_data: User data array (ratings)
        user_idx: User index to query

    Returns:
        Array of (movie_idx, rating) pairs
    """
    start = user_indptr[user_idx]
    end = user_indptr[user_idx + 1]

    movies = user_indices[start:end]
    ratings = user_data[start:end]

    return np.column_stack((movies, ratings))


def get_movie_ratings(movie_indptr, movie_indices, movie_data, movie_idx):
    """
    Get all ratings for a specific movie using CSR format.

    Args:
        movie_indptr: Movie indptr array
        movie_indices: Movie indices array (user IDs)
        movie_data: Movie data array (ratings)
        movie_idx: Movie index to query

    Returns:
        Array of (user_idx, rating) pairs
    """
    start = movie_indptr[movie_idx]
    end = movie_indptr[movie_idx + 1]

    users = movie_indices[start:end]
    ratings = movie_data[start:end]

    return np.column_stack((users, ratings))

def load_movie_metadata(filepath, movie_dict, n_movies):
    """
    Load movie titles and genres from CSV file.

    Args:
        filepath: Path to the movies CSV file
        movie_dict: Dictionary mapping movie IDs to indices
        n_movies: Total number of movies

    Returns:
        Tuple of (movie_titles, genres) where:
            - movie_titles is a list of strings (length n_movies)
            - genres is a list of lists of genre strings (length n_movies)
    """
    # csv.field_size_limit(sys.maxsize)

    movie_titles = [""] * n_movies
    genres = [""] * n_movies

    with open(filepath, mode='r', encoding='utf-8') as movies_file:
        movie_reader = csv.reader(movies_file)
        next(movie_reader)

        for row in movie_reader:
            movie_id_str = row[0]
            title = row[1]
            genre_list = row[2].split('|')

            m_idx = movie_dict.get(movie_id_str)

            if m_idx is not None:
                movie_titles[m_idx] = title
                genres[m_idx] = genre_list

    return movie_titles, genres
