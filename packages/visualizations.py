
import numpy as np
import matplotlib.pyplot as plt
import data_loader

plot_dir = data_loader.plot_dir


def plot_metrics_features(history, filename='als_features_metrics.pdf'):
    """
    Plot training and test metrics.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    epochs = history['epochs']

    axes[0].plot(epochs, history['train_rmse'], label='Train RMSE',
                 marker='o')
    axes[0].plot(epochs, history['test_rmse'], label='Test RMSE',
                 marker='s')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('RMSE')
    axes[0].set_title('RMSE Over Epochs (with Features)')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, history['train_loss'], label='Train Loss',
                 marker='o')
    axes[1].plot(epochs, history['test_loss'], label='Test Loss',
                 marker='s')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Loss Over Epochs (with Features)')
    axes[1].legend()
    axes[1].grid(True)

    save_path = plot_dir + filename

    plt.savefig(save_path, format='pdf', dpi=200)
    print(f"Plot saved as '{filename}'")
    plt.show()

def plot_metrics(history, filename='als_metrics.pdf'):
    """
    Plot training and test metrics.

    Args:
        history: Dictionary with training history
        filename: Output filename for plot (default: 'als_metrics.pdf')
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    epochs = history['epochs']

    axes[0].plot(epochs, history['train_rmse'], label='Train RMSE',
                marker='o')
    axes[0].plot(epochs, history['test_rmse'], label='Test RMSE',
                marker='s')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('RMSE')
    axes[0].set_title('RMSE Over Epochs')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, history['train_loss'], label='Train Loss',
                marker='o')
    axes[1].plot(epochs, history['test_loss'], label='Test Loss',
                marker='s')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Loss Over Epochs')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    path = plot_dir + filename
    plt.savefig(path, format='pdf',dpi=200)
    print(f"Plot saved as '{filename}'")
    plt.show()

def plot_tuning_results(tuning_results, param_name, filename=None):
    """
    Plot results from a single hyperparameter tuning run.

    Args:
        tuning_results: Results dictionary from tune_k, tune_gamma, or
                       tune_tau_lambda_ratio
        param_name: Name of parameter ('k', 'gamma', or 'tau_lambda_ratio')
        filename: Output filename (default: auto-generated)
    """
    results = tuning_results['results']

    param_values = [r[param_name] for r in results]
    test_rmse = [r['final_test_rmse'] for r in results]

    if filename is None:
        filename = f'tuning_{param_name}.pdf'

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(param_values, test_rmse, marker='o', linewidth=2,
            markersize=8, label='Test RMSE')

    best_idx = np.argmin(test_rmse)
    ax.scatter(param_values[best_idx], test_rmse[best_idx],
               color='red', s=200, marker='*', zorder=5,
               label=f'Best: {param_values[best_idx]}')

    param_labels = {
        'k': 'k (Latent Dimensions)',
        'gamma': 'γ (Bias Regularization)',
        'tau_lambda_ratio': 'τ/λ Ratio (Vector Regularization)'
    }

    ax.set_xlabel(param_labels.get(param_name, param_name), fontsize=12)
    ax.set_ylabel('Test RMSE', fontsize=12)
    ax.set_title(f'Hyperparameter Tuning: {param_labels.get(param_name, param_name)}',
                 fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # plt.tight_layout()
    dir = plot_dir+filename
    plt.savefig(dir, format='pdf',dpi=200)
    print(f"Plot saved as '{filename}'")
    plt.show()


def plot_all_tuning_results(k_results, gamma_results, tau_results,
                            filename='all_tuning_results.pdf'):
    """
    Plot all three hyperparameter tuning results side by side.

    Args:
        k_results: Results from tune_k()
        gamma_results: Results from tune_gamma()
        tau_results: Results from tune_tau_lambda_ratio()
        filename: Output filename (default: 'all_tuning_results.pdf')
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    k_values = [r['k'] for r in k_results['results']]
    k_rmse = [r['final_test_rmse'] for r in k_results['results']]
    best_k_idx = np.argmin(k_rmse)

    axes[0].plot(k_values, k_rmse, marker='o', linewidth=2, markersize=8)
    axes[0].scatter(k_values[best_k_idx], k_rmse[best_k_idx],
                   color='red', s=200, marker='*', zorder=5)
    axes[0].set_xlabel('k (Latent Dimensions)', fontsize=12)
    axes[0].set_ylabel('Test RMSE', fontsize=12)
    axes[0].set_title('Tuning k', fontsize=14)
    axes[0].grid(True, alpha=0.3)

    gamma_values = [r['gamma'] for r in gamma_results['results']]
    gamma_rmse = [r['final_test_rmse'] for r in gamma_results['results']]
    best_gamma_idx = np.argmin(gamma_rmse)

    axes[1].plot(gamma_values, gamma_rmse, marker='o', linewidth=2,
                markersize=8)
    axes[1].scatter(gamma_values[best_gamma_idx], gamma_rmse[best_gamma_idx],
                   color='red', s=200, marker='*', zorder=5)
    axes[1].set_xlabel('γ (Bias Regularization)', fontsize=12)
    axes[1].set_ylabel('Test RMSE', fontsize=12)
    axes[1].set_title('Tuning γ', fontsize=14)
    axes[1].grid(True, alpha=0.3)

    tau_values = [r['tau_lambda_ratio'] for r in tau_results['results']]
    tau_rmse = [r['final_test_rmse'] for r in tau_results['results']]
    best_tau_idx = np.argmin(tau_rmse)

    axes[2].plot(tau_values, tau_rmse, marker='o', linewidth=2, markersize=8)
    axes[2].scatter(tau_values[best_tau_idx], tau_rmse[best_tau_idx],
                   color='red', s=200, marker='*', zorder=5)
    axes[2].set_xlabel('τ/λ Ratio (Vector Regularization)', fontsize=12)
    axes[2].set_ylabel('Test RMSE', fontsize=12)
    axes[2].set_title('Tuning τ/λ', fontsize=14)
    axes[2].grid(True, alpha=0.3)

    # plt.tight_layout()
    dir = plot_dir+filename
    plt.savefig(dir, format='pdf',dpi=200)
    print(f"Combined plot saved as '{filename}'")
    plt.show()


def plot_movie_embeddings_2d(M,
                              movie_bias,
                              movie_titles=None,
                              genres_data=None,
                              highlight_titles=None,
                              highlight_genres=None,
                              save_path=None,
                              title="2D Movie Embeddings",
                              figsize=(15, 12),
                              dpi=200,zoom=False):
    """
    Plot 2D movie embeddings with optional genre centroids and movie highlights.

    Args:
        M: Movie-factor matrix (n_movies, 2).
        movie_bias: Movie bias vector (n_movies,).
        movie_titles: List of movie titles (optional, required for highlights).
        genres_data: List of genre lists per movie (optional, for centroids).
        highlight_titles: List of specific movie titles to highlight.
        highlight_genres: List of genre names to show centroids for.
        save_path: Full file path to save the figure.
        title: Plot title.
        figsize: Figure size tuple.
        dpi: Resolution for saved figure.
    """
    if M.shape[1] != 2:
        print(f"Error: M must have 2 dimensions. Current shape: {M.shape}.")
        return

    x = M[:, 0]
    y = M[:, 1]

    fig, ax = plt.subplots(figsize=figsize)

    sc = ax.scatter(x, y, s=20, c=movie_bias, cmap='coolwarm', alpha=0.4)
    plt.colorbar(sc, label='Movie Bias')

    if highlight_genres and genres_data:
        _plot_genre_centroids(ax, x, y, genres_data, highlight_genres)

    if highlight_titles and movie_titles:
        _plot_highlighted_movies(ax, x, y, movie_titles, highlight_titles)

    ax.set_xlabel("Latent Factor 1")
    ax.set_ylabel("Latent Factor 2")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if zoom:
        plt.xlim(-1,1)
        plt.ylim(-1,1)

    if highlight_genres or highlight_titles:
        ax.legend(loc='upper right')

    if save_path:
        fig.savefig(save_path, dpi=dpi, format='pdf')
        print(f"Plot saved to: {save_path}")



    plt.show()


def _plot_genre_centroids(ax, x, y, genres_data, highlight_genres):
    """Plot centroids for specified genres."""
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8',
              '#F7DC6F', '#BB8FCE', '#85C1E2', '#F8B500', '#52B788',
              '#E63946', '#457B9D', '#F4A261', '#2A9D8F', '#E76F51',
              '#264653', '#E9C46A', '#F72585', '#7209B7', '#3A0CA3']

    if highlight_genres == 'all' or highlight_genres is True:
        all_genres = set()
        for g_list in genres_data:
            if isinstance(g_list, list):
                all_genres.update(g_list)
        all_genres.discard('')
        highlight_genres = sorted(all_genres)

    for i, genre in enumerate(highlight_genres):
        genre_indices = [idx for idx, g_list in enumerate(genres_data)
                         if genre in g_list]

        if not genre_indices:
            print(f"Warning: No movies found for genre '{genre}'")
            continue

        center_x = np.mean(x[genre_indices])
        center_y = np.mean(y[genre_indices])

        color = colors[i % len(colors)]
        ax.scatter(center_x, center_y, s=250, c=color, edgecolors='black',
                   marker='.', linewidths=3, label=genre, zorder=10)
        ax.text(center_x, center_y + 0.02, genre.upper(), fontsize=10,
                fontweight='bold', color='black', ha='center', zorder=11)


def _plot_highlighted_movies(ax, x, y, movie_titles, highlight_titles):
    """Plot and label specific movies."""
    title_to_idx = {title: i for i, title in enumerate(movie_titles) if title}

    for title in highlight_titles:
        idx = title_to_idx.get(title)

        if idx is None:
            print(f"Warning: Movie '{title}' not found")
            continue

        ax.scatter(x[idx], y[idx], s=100, c='black', marker='o',
                   edgecolors='white', linewidths=1.5, zorder=20)
        ax.text(x[idx], y[idx], f"  {title}", fontsize=9, fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none',
                          pad=2), zorder=21)


def plot_final_metric_summary(ax, results, param_name, label_map):
    """Helper for Top Row: Plots the final metric vs the parameter value."""
    x_vals = [r[param_name] for r in results]
    y_vals = [r['final_test_rmse'] for r in results]

    ax.plot(x_vals, y_vals, marker='o', linewidth=2, markersize=6, color='#2c3e50')

    best_idx = np.argmin(y_vals)
    ax.scatter(x_vals[best_idx], y_vals[best_idx],
               color='#e74c3c', s=150, zorder=5, marker='*',
               label=f'Best: {x_vals[best_idx]}')

    readable_name = label_map.get(param_name, param_name)
    ax.set_title(f"Effect of {readable_name}", fontsize=11, fontweight='bold')
    ax.set_xlabel(readable_name, fontsize=9)
    ax.set_ylabel("Final Test RMSE", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.legend()


def plot_learning_curves(ax, results, param_name):
    """Helper for Bottom Row: Plots Epoch vs RMSE for ALL parameter values."""
    cmap = plt.get_cmap('viridis')
    n_configs = len(results)

    for i, res in enumerate(results):
        val = res[param_name]
        history = res['history']
        epochs = range(1, len(history['test_rmse']) + 1)

        color = cmap(i / max(n_configs - 1, 1))

        ax.plot(epochs, history['test_rmse'],
                linestyle='-', linewidth=1.5, color=color, alpha=0.9,
                label=f'{val} (Test)')

        ax.plot(epochs, history['train_rmse'],
                linestyle='--', linewidth=1.0, color=color, alpha=0.6)

    ax.set_title(f"Learning Curves ({param_name})", fontsize=11, fontweight='bold')
    ax.set_xlabel("Epochs", fontsize=9)
    ax.set_ylabel("RMSE", fontsize=9)
    ax.grid(True, alpha=0.3)

    font_size = 8 if n_configs <= 5 else 6
    ax.legend(ncol=2, fontsize=font_size)


def plot_comprehensive_tuning(k_results, gamma_results, tau_results,
                              save_dir, filename='tuning_summary.pdf'):
    """
    Generates a 2x3 Mosaic Plot and saves it using direct string concatenation.
    """

    layout = [
        ['k_final', 'gamma_final', 'tau_final'],
        ['k_curves', 'gamma_curves', 'tau_curves']
    ]

    fig, axd = plt.subplot_mosaic(layout, figsize=(18, 10), constrained_layout=True)

    labels = {
        'k': 'Latent Factors (k)',
        'gamma': 'Bias Reg (γ)',
        'tau_lambda_ratio': 'Vector Reg Ratio (τ/λ)'
    }

    plot_final_metric_summary(axd['k_final'], k_results['results'], 'k', labels)
    plot_final_metric_summary(axd['gamma_final'], gamma_results['results'], 'gamma', labels)
    plot_final_metric_summary(axd['tau_final'], tau_results['results'], 'tau_lambda_ratio', labels)

    plot_learning_curves(axd['k_curves'], k_results['results'], 'k')
    plot_learning_curves(axd['gamma_curves'], gamma_results['results'], 'gamma')
    plot_learning_curves(axd['tau_curves'], tau_results['results'], 'tau_lambda_ratio')

    fig.suptitle(r"Hyperparameter Tuning of ${k}$,${\gamma}$ and ${\frac{\tau}{\lambda}}$", fontsize=16)

    full_path = save_dir + filename

    plt.savefig(full_path)
    print(f"Plot saved to: {full_path}")

    plt.show()