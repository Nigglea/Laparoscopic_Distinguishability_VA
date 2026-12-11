import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score, silhouette_samples
from sklearn.neighbors import NearestNeighbors

def compute_knn_purity(data, labels, k=5):
    """Calcula k-NN purity: porcentaje de vecinos que comparten la misma etiqueta."""
    nbrs = NearestNeighbors(n_neighbors=k+1).fit(data)
    distances, indices = nbrs.kneighbors(data)
    
    purities = []
    for i, neighbors in enumerate(indices):
        # Excluimos el propio punto
        neighbors = neighbors[neighbors != i]
        same_label = np.sum(labels[neighbors] == labels[i])
        purities.append(same_label / k)
    return np.mean(purities)

def clustering_metrics(data, labels, knn_k=5):
    sil = silhouette_score(data, labels)
    db = davies_bouldin_score(data, labels)
    knn_purity = compute_knn_purity(data, labels, k=knn_k)
    return {'silhouette': sil, 'davies_bouldin': db, 'knn_purity': knn_purity}

import numpy as np
from sklearn.metrics import pairwise_distances


def davies_bouldin_per_cluster(X, labels):
    """
    X: array (n_samples, n_features)
    labels: array (n_samples,)
    Returns:
        db_per_cluster: dict {label: R_i}
        db_global: float
    """

    unique_labels = np.unique(labels)
    K = len(unique_labels)

    centroids = {}
    S = {}

    # Centroides y dispersión intra-cluster
    for lab in unique_labels:
        Xc = X[labels == lab]
        centroid = np.mean(Xc, axis=0)
        centroids[lab] = centroid

        # dispersión promedio al centroide
        S[lab] = np.mean(np.linalg.norm(Xc - centroid, axis=1))

    # Distancias entre centroides
    centroid_matrix = np.vstack([centroids[lab] for lab in unique_labels])
    centroid_dist = pairwise_distances(centroid_matrix)

    db_per_cluster = {}

    for i, lab_i in enumerate(unique_labels):
        Ri_values = []

        for j, lab_j in enumerate(unique_labels):
            if i == j:
                continue

            Rij = (S[lab_i] + S[lab_j]) / centroid_dist[i, j]
            Ri_values.append(Rij)

        db_per_cluster[lab_i] = np.max(Ri_values)

    db_global = np.mean(list(db_per_cluster.values()))

    return db_per_cluster, db_global

from sklearn.neighbors import NearestNeighbors


def knn_purity_per_label(X, labels, k=5):
    """
    X: array (n_samples, n_features)
    labels: array (n_samples,)
    k: number of neighbors

    Returns:
        purity_per_label: dict {label: mean purity}
        purity_global: float
    """

    nbrs = NearestNeighbors(n_neighbors=k+1)
    nbrs.fit(X)
    distances, indices = nbrs.kneighbors(X)

    # Quitamos el primer vecino (es la propia muestra)
    indices = indices[:, 1:]

    purities = []

    for i in range(len(X)):
        neighbor_labels = labels[indices[i]]
        purity_i = np.sum(neighbor_labels == labels[i]) / k
        purities.append(purity_i)

    purities = np.array(purities)

    purity_per_label = {}
    unique_labels = np.unique(labels)

    for lab in unique_labels:
        purity_per_label[lab] = np.mean(purities[labels == lab])

    purity_global = np.mean(purities)

    return purity_per_label, purity_global


def clustering_metrics_per_label(data, labels, knn_k=5):
    silhouette_samples_all = silhouette_samples(data, labels)
    db_per_cluster, db_global = davies_bouldin_per_cluster(data, labels)
    knn_purity_per_labels, knn_purity_global = knn_purity_per_label(data, labels, k=knn_k)

    metrics_per_label = {}
    for label in np.unique(labels):
        metrics_per_label[label] = {
            'silhouette': np.mean(silhouette_samples_all[labels == label]),
            'davies_bouldin': db_per_cluster[label],
            'knn_purity': knn_purity_per_labels[label]
        }

    return metrics_per_label