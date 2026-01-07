
from .als_training import train_als


# tuning functions
def tune_k(train_user_indptr, train_user_indices, train_user_data,
           train_movie_indptr, train_movie_indices, train_movie_data,
           test_user_indptr, test_user_indices, test_user_data,
           test_movie_indptr, test_movie_indices, test_movie_data,
           n_users, n_movies, k_values=None, lambda_reg=1.0, gamma=0.2,
           tau=15, n_epochs=5):
    """
    Tune the number of latent dimensions (k).

    Args:
        All CSR data parameters
        n_users: Number of users
        n_movies: Number of movies
        k_values: List of k values to test (default: [5, 10, 15, 20, 25])
        lambda_reg: Precision parameter (default: 1.0)
        gamma: Bias regularization (default: 0.2)
        tau: Vector regularization (default: 15)
        n_epochs: Number of epochs (default: 5)

    Returns:
        Dictionary with results and best configuration
    """
    if k_values is None:
        k_values = [5, 10, 15, 30, 40]

    results = []
    best_rmse = float('inf')
    best_config = None
    best_result = None

    print("=" * 80)
    print("TUNING: k (Latent Dimensions)")
    print("=" * 80)
    print(f"Testing k values: {k_values}")
    print(f"Fixed: lambda={lambda_reg}, gamma={gamma}, tau={tau}")
    print(f"Epochs: {n_epochs}")
    print("=" * 80)
    print()

    for i, k in enumerate(k_values, 1):
        print(f"[{i}/{len(k_values)}] Testing k={k}")

        result = train_als(
            train_user_indptr, train_user_indices, train_user_data,
            train_movie_indptr, train_movie_indices, train_movie_data,
            test_user_indptr, test_user_indices, test_user_data,
            test_movie_indptr, test_movie_indices, test_movie_data,
            n_users, n_movies, k=k, lambda_reg=lambda_reg,
            gamma=gamma, tau=tau, n_epochs=n_epochs
        )

        final_test_rmse = result['history']['test_rmse'][-1]

        config_result = {
            'k': k,
            'final_test_rmse': final_test_rmse,
            'history': result['history']
        }
        results.append(config_result)

        print(f"    Final Test RMSE: {final_test_rmse:.5f}")

        if final_test_rmse < best_rmse:
            best_rmse = final_test_rmse
            best_config = {'k': k}
            best_result = result
            print("    *** New best! ***")
        print()

    print("=" * 80)
    print(f"Best k: {best_config['k']} (Test RMSE: {best_rmse:.5f})")
    print("=" * 80)

    return {'results': results, 'best_config': best_config,
            'best_result': best_result}


def tune_gamma(train_user_indptr, train_user_indices, train_user_data,
               train_movie_indptr, train_movie_indices, train_movie_data,
               test_user_indptr, test_user_indices, test_user_data,
               test_movie_indptr, test_movie_indices, test_movie_data,
               n_users, n_movies, gamma_values=None, k=15, lambda_reg=1.0,
               tau=15, n_epochs=5):
    """
    Tune the bias regularization parameter (gamma).

    Args:
        All CSR data parameters
        n_users: Number of users
        n_movies: Number of movies
        gamma_values: List of gamma values to test (default: [0.1, 0.2, 0.5, 1.0, 2.0])
        k: Number of latent dimensions (default: 10)
        lambda_reg: Precision parameter (default: 1.0)
        tau: Vector regularization (default: 15)
        n_epochs: Number of epochs (default: 5)

    Returns:
        Dictionary with results and best configuration
    """
    if gamma_values is None:
        gamma_values = [0.1, 0.5, 1, 2.5, 5]

    results = []
    best_rmse = float('inf')
    best_config = None
    best_result = None

    print("=" * 80)
    print("TUNING: gamma (Bias Regularization)")
    print("=" * 80)
    print(f"Testing gamma values: {gamma_values}")
    print(f"Fixed: k={k}, lambda={lambda_reg}, tau={tau}")
    print(f"Epochs: {n_epochs}")
    print("=" * 80)
    print()

    for i, gamma in enumerate(gamma_values, 1):
        print(f"[{i}/{len(gamma_values)}] Testing gamma={gamma}")

        result = train_als(
            train_user_indptr, train_user_indices, train_user_data,
            train_movie_indptr, train_movie_indices, train_movie_data,
            test_user_indptr, test_user_indices, test_user_data,
            test_movie_indptr, test_movie_indices, test_movie_data,
            n_users, n_movies, k=k, lambda_reg=lambda_reg,
            gamma=gamma, tau=tau, n_epochs=n_epochs
        )

        final_test_rmse = result['history']['test_rmse'][-1]

        config_result = {
            'gamma': gamma,
            'final_test_rmse': final_test_rmse,
            'history': result['history']
        }
        results.append(config_result)

        print(f"    Final Test RMSE: {final_test_rmse:.5f}")

        if final_test_rmse < best_rmse:
            best_rmse = final_test_rmse
            best_config = {'gamma': gamma}
            best_result = result
            print("    *** New best! ***")
        print()

    print("=" * 80)
    print(f"Best gamma: {best_config['gamma']} (Test RMSE: {best_rmse:.5f})")
    print("=" * 80)

    return {'results': results, 'best_config': best_config,
            'best_result': best_result}


def tune_tau_lambda_ratio(train_user_indptr, train_user_indices,
                          train_user_data, train_movie_indptr,
                          train_movie_indices, train_movie_data,
                          test_user_indptr, test_user_indices, test_user_data,
                          test_movie_indptr, test_movie_indices,
                          test_movie_data, n_users, n_movies,
                          tau_lambda_ratios=None, k=15, lambda_reg=1.0,
                          gamma=0.5, n_epochs=5):
    """
    Tune the tau/lambda ratio (vector regularization).

    Lambda is fixed at 1.0, and tau = ratio * lambda.

    Args:
        All CSR data parameters
        n_users: Number of users
        n_movies: Number of movies
        tau_lambda_ratios: List of ratios to test (default: [5, 10, 15, 20, 25])
        k: Number of latent dimensions (default: 10)
        lambda_reg: Precision parameter (default: 1.0)
        gamma: Bias regularization (default: 0.2)
        n_epochs: Number of epochs (default: 5)

    Returns:
        Dictionary with results and best configuration
    """
    if tau_lambda_ratios is None:
        tau_lambda_ratios = [1, 12, 15, 20, 25]

    results = []
    best_rmse = float('inf')
    best_config = None
    best_result = None

    print("=" * 80)
    print("TUNING: tau/lambda Ratio (Vector Regularization)")
    print("=" * 80)
    print(f"Testing tau/lambda ratios: {tau_lambda_ratios}")
    print(f"Fixed: k={k}, lambda={lambda_reg}, gamma={gamma}")
    print(f"Epochs: {n_epochs}")
    print("=" * 80)
    print()

    for i, ratio in enumerate(tau_lambda_ratios, 1):
        tau = ratio * lambda_reg
        print(f"[{i}/{len(tau_lambda_ratios)}] Testing tau/lambda={ratio} "
              f"(tau={tau})")

        result = train_als(
            train_user_indptr, train_user_indices, train_user_data,
            train_movie_indptr, train_movie_indices, train_movie_data,
            test_user_indptr, test_user_indices, test_user_data,
            test_movie_indptr, test_movie_indices, test_movie_data,
            n_users, n_movies, k=k, lambda_reg=lambda_reg,
            gamma=gamma, tau=tau, n_epochs=n_epochs
        )

        final_test_rmse = result['history']['test_rmse'][-1]

        config_result = {
            'tau_lambda_ratio': ratio,
            'tau': tau,
            'final_test_rmse': final_test_rmse,
            'history': result['history']
        }
        results.append(config_result)

        print(f"    Final Test RMSE: {final_test_rmse:.5f}")

        if final_test_rmse < best_rmse:
            best_rmse = final_test_rmse
            best_config = {'tau_lambda_ratio': ratio, 'tau': tau}
            best_result = result
            print("    *** New best! ***")
        print()

    print("=" * 80)
    print(f"Best tau/lambda ratio: {best_config['tau_lambda_ratio']} "
          f"(Test RMSE: {best_rmse:.5f})")
    print("=" * 80)

    return {'results': results, 'best_config': best_config,
            'best_result': best_result}


