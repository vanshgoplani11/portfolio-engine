import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform


class HierarchicalRiskParity:
    """
    Hierarchical Risk Parity (HRP) portfolio optimization engine.
    Uses linkage clustering on correlation distance matrices to compute
    risk-balanced allocations without matrix inversion.
    """

    def __init__(self, cov_matrix: pd.DataFrame):
        self.cov = cov_matrix
        # Extract correlation matrix from covariance matrix
        v = np.sqrt(np.diag(self.cov))
        outer_v = np.outer(v, v)
        self.corr = self.cov / outer_v

    def _compute_distance_matrix(self) -> np.ndarray:
        """Converts correlation matrix into angular distance metric D(i,j)."""
        # Clip to avoid floating point precision issues causing sqrt(-eps)
        corr_clipped = np.clip(self.corr.values, -1.0, 1.0)
        dist = np.sqrt(0.5 * (1.0 - corr_clipped))
        dist_copy = dist.copy()
        np.fill_diagonal(dist_copy, 0.0)
        return dist_copy

    def _get_quasi_diag(self, link: np.ndarray) -> list[int]:
        """Reorders assets based on hierarchical linkage dendrogram structure."""
        link = link.astype(int)
        sort_ix = [link[-1, 0], link[-1, 1]]
        num_items = link[-1, 3]

        while max(sort_ix) >= num_items:
            sort_ix_new = []
            for item in sort_ix:
                if item >= num_items:
                    sort_ix_new.append(link[item - num_items, 0])
                    sort_ix_new.append(link[item - num_items, 1])
                else:
                    sort_ix_new.append(item)
            sort_ix = sort_ix_new

        return sort_ix

    def _get_cluster_var(self, cluster_items: list[str]) -> float:
        """Calculates inverse-variance weighted variance for an asset cluster."""
        cov_slice = self.cov.loc[cluster_items, cluster_items]
        inv_diag = 1.0 / np.diag(cov_slice)
        weights = inv_diag / np.sum(inv_diag)
        cluster_variance = float(weights @ cov_slice.values @ weights)
        return cluster_variance

    def compute_weights(self) -> pd.Series:
        """Executes full HRP algorithm: Distance -> Linkage -> Quasi-Diagonalization -> Recursive Bisection."""
        dist_matrix = self._compute_distance_matrix()
        condensed_dist = squareform(dist_matrix)
        link = linkage(condensed_dist, method="single")

        sort_ix = self._get_quasi_diag(link)
        ordered_assets = self.cov.columns[sort_ix].tolist()

        weights = pd.Series(1.0, index=ordered_assets)
        clusters = [ordered_assets]

        while len(clusters) > 0:
            clusters = [
                c[j:k]
                for c in clusters
                if len(c) > 1
                for j, k in ((0, len(c) // 2), (len(c) // 2, len(c)))
            ]

            for i in range(0, len(clusters), 2):
                cluster_left = clusters[i]
                cluster_right = clusters[i + 1]

                var_left = self._get_cluster_var(cluster_left)
                var_right = self._get_cluster_var(cluster_right)

                alpha = 1.0 - var_left / (var_left + var_right)

                weights[cluster_left] *= alpha
                weights[cluster_right] *= 1.0 - alpha

        return weights.reindex(self.cov.columns)