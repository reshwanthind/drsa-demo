import os

from nptyping import NDArray
from sklearn.cluster import KMeans


import numpy as np

from cxai import netdissect, utils as putils

from .base import Inspector
from .bases.random import RandomBasisInspector
from .bases.group import (
    GroupBasisInspector,
    NetDissectInspector,
    NetDissectCompleteInspector,
)


class BasisProducer:
    def __call__(
        self,
        basis_name: str,
        arch: str,
        layer: str,
        layer_dimensions: int,
        num_subspaces: int,
        subspace_size: int,
        base_dir: str,
        **kwargs,
    ) -> Inspector:
        raise NotImplementedError("")


class RandomBasisProducer(BasisProducer):
    def __call__(
        self,
        basis_name: str,
        arch: str,
        layer: str,
        layer_dimensions: int,
        num_subspaces: int,
        subspace_size: int,
        base_dir: str,
        **kwargs,
    ):
        seed = int(basis_name[6])

        return RandomBasisInspector(
            num_subspaces=num_subspaces,
            subspace_size=subspace_size,
            layer=layer,
            dims=layer_dimensions,
            seed=seed,
        )


class MaxRelevanceFilterProducer(BasisProducer):
    def __call__(
        self,
        basis_name: str,
        arch: str,
        layer: str,
        layer_dimensions: int,
        num_subspaces: int,
        subspace_size: int,
        base_dir: str,
        **kwargs,
    ):

        assert num_subspaces == 1, "this basis only works with num-subspaces=1"

        act = np.load(
            os.path.join(
                putils.parent_dir(base_dir),
                "act.npy",
            )
        )
        ctx = np.load(os.path.join(base_dir, "ctx.npy"))

        rel = act * ctx

        score = np.mean(rel, axis=0)
        assert score.shape == (layer_dimensions,)
        sorted_indices = np.argsort(score)[::-1][:subspace_size]

        weights = np.zeros((layer_dimensions, subspace_size))

        weights[sorted_indices, list(range(subspace_size))] = 1

        assert np.argwhere(weights[:, 0]).reshape(-1) == sorted_indices[:1]

        return GroupBasisInspector(layer=layer, weights=weights[:, None, :].copy())


class EigenBasisProducer(BasisProducer):
    def _construct_matrix(self, base_dir: str) -> NDArray:
        raise NotImplementedError()

    def __call__(
        self,
        basis_name: str,
        arch: str,
        layer: str,
        layer_dimensions: int,
        num_subspaces: int,
        subspace_size: int,
        base_dir: str,
        **kwargs,
    ):

        nh = num_subspaces * subspace_size
        assert nh <= layer_dimensions

        print(f"Constructing eigvecs basis from {base_dir}")

        matrix = self._construct_matrix(base_dir)

        assert matrix.shape == (layer_dimensions, layer_dimensions)

        _, eigvecs = np.linalg.eigh(matrix)

        # by convention, numpy returns eigvectors in the ascending order of eigvalues
        # so, we sort them in descending order instead.
        eigvecs = eigvecs[:, ::-1].copy()
        selected_eigvecs = eigvecs[:, :nh]

        assert selected_eigvecs.shape[0] == layer_dimensions

        weights = np.reshape(
            selected_eigvecs, (layer_dimensions, num_subspaces, subspace_size)
        )

        # sanity checks
        for six in range(num_subspaces):
            jix = np.random.randint(low=0, high=subspace_size)
            np.testing.assert_allclose(
                weights[:, six, jix], eigvecs[:, subspace_size * six + jix]
            )

        return GroupBasisInspector(layer=layer, weights=weights)


class PCABasisProducer(EigenBasisProducer):
    def _construct_matrix(self, base_dir):
        print("Constructing PCA basis from `uncentered covariance` matrix")
        # This basis is constructed from eigenvectors of E[aa^t],
        # i.e., outer-product of activation vectors.
        # Therefore, this is not exactly PCA per se because of non-centering.
        act = np.load(os.path.join(putils.parent_dir(base_dir), "act.npy"))

        uncentered_cov = act.T @ act / act.shape[0]

        return uncentered_cov


class PRCABasisProducer(EigenBasisProducer):
    def _construct_matrix(self, base_dir):
        print("Constructing PRCA basis from `A.T @ C + C.T @ A` matrix")

        # This basis is formed from eigenvectors (u's) that maximize E[(u^T a)(u^T c)].
        act = np.load(os.path.join(putils.parent_dir(base_dir), "act.npy"))
        ctx = np.load(os.path.join(base_dir, "ctx.npy"))

        uncentered_cov = (act.T @ ctx + ctx.T @ act) / act.shape[0]

        return uncentered_cov


class NetDissectProducer(BasisProducer):
    def __call__(
        self,
        basis_name: str,
        arch: str,
        layer: str,
        layer_dimensions: int,
        num_subspaces: int,
        subspace_size: int,
        base_dir: str,
        **kwargs,
    ):
        print(f"Using NetDissect Basis for {arch}-{layer}")

        (
            concepts,
            mat_basis,
            filters_per_concept,
        ) = netdissect.get_netdissect_concepts_and_basis_matrix(arch, layer)

        print(f"> we have {len(concepts)} unique concepts")
        print(f"Remark: we don't any any thresholding as in the original work")

        kwargs = dict(
            layer=layer,
            weights=mat_basis,
            subspace_coefficients=1 / filters_per_concept,
        )

        if "complete" in basis_name:
            print(
                "[attention]: we use the complete version of NetDissect basis"
                + "where the last subspace is manualy set to the complement of the first top_k - 1 subspaces."
                + "Remark: we also manually set its index to be None."
            )
            return NetDissectCompleteInspector(**kwargs)
        else:
            return NetDissectInspector(**kwargs)


class LearntBasisProducer(BasisProducer):
    def __call__(
        self,
        basis_name: str,
        arch: str,
        layer: str,
        layer_dimensions: int,
        num_subspaces: int,
        subspace_size: int,
        base_dir: str,
        **kwargs,
    ):
        basis_name = basis_name.split("--")[-1]

        weights_path = os.path.join(
            base_dir,
            "bases",
            basis_name,
            "weights.npy",
        )

        weights = np.load(weights_path)
        print(f"Using learnt basis from {weights_path}")
        print("> shape", weights.shape)

        return GroupBasisInspector(layer=layer, weights=weights)


class ClusterBasisProducer(BasisProducer):
    """
    Produces a basis using K-Means clustering on the activation vectors.
    The cluster centers (heads) act as the basis vectors for the subspaces.
    """
    def __call__(
        self,
        basis_name: str,
        arch: str,
        layer: str,
        layer_dimensions: int,
        num_subspaces: int,
        subspace_size: int,
        base_dir: str,
        use_context: bool = False, # Set True to cluster context vectors instead
        **kwargs,
    ):
        print(f"Constructing Cluster Basis (K={num_subspaces}) from {base_dir}")

        # 1. Load the data (Activations or Context)
        # We assume data is stored in the parent dir or base dir as observed in other producers
        if use_context:
            print("> Using Context vectors for clustering")
            data_path = os.path.join(base_dir, "ctx.npy")
        else:
            print("> Using Activation vectors for clustering")
            # Typically act.npy is in the parent directory of the basis dir in this repo structure
            data_path = os.path.join(putils.parent_dir(base_dir), "act.npy")
            
        data = np.load(data_path)
        
        # Ensure data is shape (N, D) where D is layer_dimensions
        # If data is (N, C, H, W), flatten spatial dims into N
        if len(data.shape) == 4:
            N, C, H, W = data.shape
            data = data.transpose(0, 2, 3, 1).reshape(-1, C)
        elif len(data.shape) > 2:
            data = data.reshape(-1, layer_dimensions)
            
        print(f"> Data shape for clustering: {data.shape}")

        # 2. Run K-Means Clustering
        print(f"> Running K-Means with {num_subspaces} clusters...")
        kmeans = KMeans(n_clusters=num_subspaces, random_state=42, n_init=10)
        kmeans.fit(data)
        
        # The centroids are our "cluster heads"
        # Shape: (num_subspaces, layer_dimensions)
        centroids = kmeans.cluster_centers_

        # 3. Construct the weights matrix for the Inspector
        # The Inspector expects weights of shape: (layer_dimensions, num_subspaces, subspace_size)
        
        weights = np.zeros((layer_dimensions, num_subspaces, subspace_size))
        
        if subspace_size == 1:
            # If subspace size is 1, we simply use the normalized centroids
            norms = np.linalg.norm(centroids, axis=1, keepdims=True)
            normalized_centroids = centroids / (norms + 1e-8)
            # Transpose to (D, K) then reshape to (D, K, 1)
            weights = normalized_centroids.T.reshape(layer_dimensions, num_subspaces, 1)
        else:
            # If subspace size > 1, we perform PCA on each cluster to find the top components
            print(f"> Subspace size is {subspace_size}, performing PCA per cluster...")
            labels = kmeans.labels_
            for k in range(num_subspaces):
                # Get all vectors belonging to cluster k
                cluster_vectors = data[labels == k]
                
                if len(cluster_vectors) < subspace_size:
                    print(f"  Warning: Cluster {k} has fewer samples than subspace size.")
                    # Fallback: fill with random orthogonal vectors or just the centroid repeated
                    # Here we just use the centroid for the first dim
                    weights[:, k, 0] = centroids[k] / (np.linalg.norm(centroids[k]) + 1e-8)
                    continue

                # Uncentered PCA (SVD) on the cluster members
                # Covariance matrix: X^T @ X
                cov = cluster_vectors.T @ cluster_vectors
                _, eigvecs = np.linalg.eigh(cov)
                
                # Take top 'subspace_size' eigenvectors (sorted descending)
                # eigvecs are columns, so we take the last 'subspace_size' columns
                top_k_eigs = eigvecs[:, ::-1][:, :subspace_size]
                weights[:, k, :] = top_k_eigs

        print(f"> Final weights shape: {weights.shape}")
        
        return GroupBasisInspector(layer=layer, weights=weights)