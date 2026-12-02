# -*- coding: utf-8 -*-
"""
Plain-language explanations for clustering metrics (Results) and plots (Visualization).

Each entry describes what the metric or chart shows, how to interpret it, and why it is
useful when comparing unsupervised pipeline combinations.
"""

CLUSTERING_RESULTS_METRIC_EXPLANATIONS = """CLUSTERING RESULTS — METRIC EXPLANATIONS
What the numbers on each pipeline card mean

────────────────────────────────────────────────────────────
HOW TO READ THE RESULTS CARDS
────────────────────────────────────────────────────────────
Each pipeline combination shows internal validation metrics computed on the feature
matrix after cleaning, imputation, scaling, and feature selection — then clustered
by the chosen algorithm (K-Means, DBSCAN, etc.).

Clustering is unsupervised: there are no train/test labels. Metrics describe how
well-separated and compact the discovered clusters are on the data used for the search.

Compare pipelines using several metrics together — no single score captures cluster
quality for every dataset or algorithm.

────────────────────────────────────────────────────────────
INTERNAL CLUSTERING METRICS
────────────────────────────────────────────────────────────

SILHOUETTE SCORE
  What it is: Average measure of how similar each point is to its own cluster compared
  to other clusters. Based on mean intra-cluster distance vs nearest-cluster distance.
  Range: −1 to +1 (higher is better; near 0 = overlapping clusters; negative = likely
  misassigned points).
  Why we use it: Primary ranking metric in this GUI — intuitive global score of
  separation and cohesion.
  Caution: Favours convex, similarly sized clusters; can favour more clusters on some
  datasets. Not defined for DBSCAN when only one cluster remains (excluding noise).

CALINSKI–HARABASZ INDEX (VARIANCE RATIO CRITERION)
  What it is: Ratio of between-cluster dispersion to within-cluster dispersion.
  Range: 0 to +∞ (higher is better).
  Why we use it: Fast, scale-sensitive measure of cluster separation.
  Caution: Tends to favour more clusters; compare pipelines relatively, not across
  different datasets without context.

DAVIES–BOULDIN INDEX
  What it is: Average similarity between each cluster and its most similar cluster
  (lower within-cluster scatter relative to between-cluster separation = better).
  Range: 0 to +∞ (lower is better).
  Why we use it: Complements Silhouette — explicitly penalises clusters that are too
  close to each other.
  Caution: Like Silhouette, assumes roughly spherical clusters for many algorithms.

DUNN INDEX
  What it is: Ratio of the smallest distance between points in different clusters to
  the largest within-cluster diameter.
  Range: 0 to +∞ (higher is better).
  Why we use it: Rewards compact, well-separated clusters in one interpretable score.
  Caution: Sensitive to outliers; can be expensive on very large N. Reported for
  partition-style models (K-Means, Agglomerative, Genie, GMM, Spectral, Birch).

INERTIA / WCSS (K-MEANS)
  What it is: Within-cluster sum of squared distances to cluster centroids.
  Range: 0 to +∞ (lower is better for a fixed K).
  Why we use it: Same quantity used by the Elbow plot — now also shown on Results cards.
  Caution: Always decreases as K grows; compare only pipelines with similar K, or use
  with Silhouette / Dunn.

BIC / AIC / LOG-LIKELIHOOD (GMM)
  What they are: Model-selection criteria from the fitted Gaussian mixture.
  BIC/AIC: lower is better; Log-Likelihood: higher is better.
  Why we use them: Likelihood-based fit quality beyond geometric Silhouette/CH/DB.
  Caution: BIC/AIC penalise complexity differently; use them to compare GMM pipelines,
  not against K-Means inertia.

────────────────────────────────────────────────────────────
BENCHMARK METRICS (OPTIONAL — WHEN GROUND TRUTH IS PROVIDED)
────────────────────────────────────────────────────────────

ADJUSTED RAND INDEX (ARI)
  What it is: Agreement between predicted cluster labels and a known class column,
  corrected for chance. Range: −1 to +1 (1 = perfect match; 0 ≈ random).
  Why we use it: Standard benchmark score for clustering on labelled datasets.
  Caution: Evaluation only — not used to rank pipelines in this GUI. DBSCAN noise
  points (label −1) are included in the comparison.

NORMALIZED MUTUAL INFORMATION (NMI)
  What it is: Mutual information between predicted clusters and true classes,
  normalized to 0–1 (higher = more agreement).
  Why we use it: Complements ARI; less sensitive to the number of clusters.
  Caution: Requires a benchmark label column; does not reflect geometric quality
  on unlabelled production data.

────────────────────────────────────────────────────────────
CLUSTER STRUCTURE SUMMARIES
────────────────────────────────────────────────────────────

NUMBER OF CLUSTERS (n_clusters)
  What it is: Count of distinct cluster labels (excluding DBSCAN noise label −1).
  Why we use it: Confirms the algorithm found the expected number of groups — e.g.
  K-Means with k=5 should report 5 clusters unless degenerate.

MIN / MAX CLUSTER SIZE
  What they are: Smallest and largest cluster by point count.
  Why we use them: Detect imbalanced solutions — one huge cluster and tiny outliers
  may score well on average metrics but be useless for segmentation.

CLUSTER SIZE BALANCE / IMBALANCE
  Balance: min_size / max_size (1 = equal sizes; lower = more uneven).
  Imbalance: max_size / min_size (1 = equal sizes; higher = more uneven).
  Why we use them: Quick, user-friendly view of whether segments are usable sizes.

NOISE FRACTION (DBSCAN / OPTICS)
  What it is: Fraction of points labelled as noise (cluster id −1).
  Why we use it: High noise fraction may mean eps/min_samples are too strict, or the
  data has no clear density structure.
  Caution: Only meaningful for density-based models that assign a noise label.

CORE / BORDER / NOISE POINTS (DBSCAN)
  What they are: Counts of core points, border points, and noise points.
  OPTICS and HDBSCAN have no single-radius core points, so only noise is counted.
  Why we use them: Explains density structure more clearly than noise fraction alone
  (e.g. many border points vs a solid core).

────────────────────────────────────────────────────────────
QUICK COMPARISON GUIDE
────────────────────────────────────────────────────────────
  Goal                              | Metrics to prioritise
  ----------------------------------|----------------------------------
  Overall cluster quality           | Silhouette Score (higher)
  Penalise overlapping clusters     | Davies–Bouldin Index (lower)
  Alternative separation check      | Calinski–Harabasz / Dunn (higher)
  Density-based tuning (DBSCAN)     | Noise fraction, core/border/noise counts
  Balanced segment sizes            | Size balance / imbalance, min / max size
  K-Means compactness               | Inertia (WCSS) (lower, fixed K)
  GMM statistical fit               | BIC / AIC (lower), Log-Likelihood (higher)
  Benchmark recovery (optional)     | Adjusted Rand Index, NMI, Fowlkes–Mallows (higher)
  Compare pipelines in Results      | Silhouette, Calinski–Harabasz, Davies–Bouldin, DISCO, DBCV (not auto-ranked)

────────────────────────────────────────────────────────────
NOTES
────────────────────────────────────────────────────────────
• Metrics require at least two valid clusters; single-cluster or all-noise solutions
  show N/A for Silhouette, Calinski–Harabasz, Davies–Bouldin, and Dunn.
• Internal metrics do not use external ground-truth labels — they measure geometric
  / likelihood cluster structure only.
• When a benchmark label column is provided, Adjusted Rand Index, Normalized
  Mutual Information, and Fowlkes–Mallows Index compare discovered clusters to
  known classes. They are for evaluation only and do not affect pipeline ranking.
• For visual confirmation of cluster shape and overlap, use Single Pipeline
  in the Visualization section.
"""


_CLUSTER_COUNT_K_MODELS = frozenset({
    'K-Means',
    'Agglomerative Clustering',
    'Genie',
    'Gaussian Mixture Model',
    'Spectral Clustering',
    'Birch',
})

_DENSITY_AUTO_COUNT_MODELS = frozenset({'OPTICS'})


def get_clustering_dbscan_density_options_explanation(model_name: str) -> str:
    """
    Plain-language help for DBSCAN Models-panel eps / min_samples Auto / Fixed controls.
    """
    if model_name != 'DBSCAN':
        return ''

    try:
        from clustering_config import (
            dbscan_eps_search_values,
            dbscan_min_samples_search_values,
        )
    except ImportError:
        from .clustering_config import (
            dbscan_eps_search_values,
            dbscan_min_samples_search_values,
        )

    eps_values = dbscan_eps_search_values()
    ms_values = dbscan_min_samples_search_values()
    eps_lo, eps_hi = float(min(eps_values)), float(max(eps_values))
    ms_lo, ms_hi = int(min(ms_values)), int(max(ms_values))

    return (
        'Density options (Models panel)\n'
        '──────────────────────────────\n'
        'When DBSCAN is selected, the card shows:\n'
        '  (•) Auto   ( ) Fixed   eps [number]   min_samples [number]\n\n'
        'AUTO (default)\n'
        f'  Search tries eps from {eps_lo:g} to {eps_hi:g} and min_samples from {ms_lo} to '
        f'{ms_hi} (see hyperparameter list below). The best pair is chosen by the DISCO '
        'index (density-based validation that also checks noise labels), preferring '
        'results with at most 30% noise and at most 90% of the rows in one cluster.\n\n'
        'FIXED\n'
        '  Pin exactly one eps and one min_samples value. Search uses only that pair; '
        'other hyperparameters are still tuned if applicable.\n'
        '  Use Fixed when:\n'
        '    • A k-distance plot in Visualization suggests a specific eps\n'
        '    • You want to hold min_samples constant while sweeping eps (or vice versa)\n\n'
        'RULES\n'
        f'  • eps: {eps_lo:g}–{eps_hi:g}; must be positive\n'
        f'  • min_samples: {ms_lo}–{ms_hi}; must be at least 2 and less than row count\n'
        '  • Cluster count is not set directly — it emerges from density parameters\n'
        '  • Noise points receive label −1\n\n'
        'Note: OPTICS does not offer these controls — its cluster count remains fully '
        'automatic during search.'
    )


def get_clustering_cluster_count_options_explanation(model_name: str) -> str:
    """
    Plain-language help for the Models-panel Cluster / Components Auto / Fixed controls.
    Shown in each algorithm info dialog.
    """
    if model_name in _DENSITY_AUTO_COUNT_MODELS:
        return (
            'Cluster count options (Models panel)\n'
            '────────────────────────────────────\n'
            'Not available for this algorithm.\n\n'
            f'{model_name} is density-based: the number of clusters is not set directly. '
            'It emerges from min_samples / xi / min_cluster_size during search.\n\n'
            'Use the Visualization step instead:\n'
            '  • k-distance graph — choose a sensible eps for DBSCAN\n'
            '  • Core / Border / Noise — see how density parameters split the data\n'
            '  • OPTICS reachability — review variable-density structure\n'
            '  • HDBSCAN condensed tree — see which clusters HDBSCAN selected\n\n'
            'Noise points receive label −1. Candidates with more than 50% noise are '
            'rejected; those with at most 30% noise and at most 90% of the rows in one '
            'cluster are preferred, and within each group candidates are compared by '
            'the DISCO index.'
        )

    if model_name not in _CLUSTER_COUNT_K_MODELS:
        return ''

    try:
        from clustering_config import cluster_count_spin_bounds, cluster_count_ui_label
    except ImportError:
        from .clustering_config import cluster_count_spin_bounds, cluster_count_ui_label

    lo, hi = cluster_count_spin_bounds(model_name)
    count_label = cluster_count_ui_label(model_name)
    param_name = (
        'n_components'
        if model_name == 'Gaussian Mixture Model'
        else 'n_clusters'
    )
    inline_label = 'Components' if model_name == 'Gaussian Mixture Model' else 'Cluster'
    criterion = (
        'The best value is chosen by BIC (lower is better).'
        if model_name == 'Gaussian Mixture Model'
        else 'The best value is chosen by the mean rank of Silhouette, Calinski–Harabasz '
        'and Davies–Bouldin (ties: Silhouette).'
    )

    return (
        f'Cluster count options (Models panel)\n'
        f'────────────────────────────────────\n'
        f'When this algorithm is selected, the card shows:\n'
        f'  {inline_label}: (•) Auto   ( ) Fixed   [number]\n\n'
        f'AUTO (default)\n'
        f'  Search tries {param_name} from {lo} to {hi} together with the other '
        f'hyperparameters listed below (init, linkage, covariance type, etc.). '
        f'{criterion}\n\n'
        f'FIXED\n'
        f'  Pin exactly one {count_label.lower()} count. Search uses only that '
        f'{param_name} value; other hyperparameters are still tuned.\n'
        f'  Use Fixed when:\n'
        f'    • You already know how many segments / groups you need\n'
        f'    • Elbow, Calinski–Harabasz, or Davies–Bouldin plots in Visualization '
        f'suggest a k you prefer over the automatic search winner\n\n'
        f'RULES\n'
        f'  • Minimum {lo}; maximum {hi} in this GUI\n'
        f'  • Must be at least 2 and less than the number of data rows\n'
        f'  • Fixed {count_label.lower()} appears in Final_Results as Best parameters\n\n'
        f'Note: OPTICS does not offer cluster-count control — its cluster count is '
        f'automatic (density-based). DBSCAN offers optional ε / min_samples controls instead.'
    )


def get_clustering_results_metric_explanations() -> str:
    """Return the full metric-explanations text for the Results section dialog."""
    return CLUSTERING_RESULTS_METRIC_EXPLANATIONS


CLUSTERING_VISUALIZATION_PLOT_EXPLANATIONS = """CLUSTERING VISUALIZATION — PLOT EXPLANATIONS
What each chart shows and why you would generate it

────────────────────────────────────────────────────────────
HOW TO USE THE VISUALIZATION SECTION
────────────────────────────────────────────────────────────
Load Final_Results.csv in the Results section first. Search does not write diagnostic
PNGs; charts are built live here from assignments, transformed-features, and profiles
CSVs in your clustering search output folder.

Two main sections:
  • Single Pipeline — diagnostics for one pipeline configuration.
  • Pipelines Comparison — same plot type across several shortlisted pipelines
    (side-by-side panels).

Plot buttons are grouped into four sections:
  1) Cluster Visualization — 2D embedding scatter plots
  2) Parameter Selection — choose k, eps, GMM components, hierarchical cut, OPTICS tuning
  3) Cluster Quality Diagnostics — silhouette and density-role views for the fitted solution
  4) Cluster Profiling — cluster sizes and feature-level interpretation

────────────────────────────────────────────────────────────
1. CLUSTER VISUALIZATION (2D EMBEDDING SCATTER PLOTS)
────────────────────────────────────────────────────────────

COMPONENT SCATTER
  What it shows: Points coloured by cluster in the same feature space the pipeline used
  for clustering — after sequential Feature Selection then Dimensionality Reduction
  (PCA → PC1/PC2/…, ICA → IC1/IC2/…, KernelPCA → KPC1/KPC2/…,
  or selected original features when DR is None).
  Axis picker: Use the X and Y dropdowns in the plot toolbar to choose which components or
  features appear on each axis (default: first vs second).
  Why generate it: Check whether clusters separate in the space the algorithm actually saw,
  not in a separate visualization-only PCA.
  When to use: First visual check after shortlisting by Silhouette score.

t-SNE and UMAP plots below are separate exploratory embeddings and do not depend on the
pipeline's Feature Selection / Dimensionality Reduction methods.

t-SNE SCATTER PLOT
  What it shows: 2D t-SNE embedding coloured by cluster (subsampled and PCA-reduced on large datasets).
  Why generate it: Reveals non-linear structure and local neighbourhoods that PCA may hide.
  Caution: Stochastic — distances between distant groups are not strictly meaningful.

UMAP SCATTER PLOT
  What it shows: 2D UMAP embedding coloured by cluster (subsampled and PCA-reduced; requires umap-learn).
  Why generate it: Often preserves global structure better than t-SNE while showing
  local separation; useful for presentation.

────────────────────────────────────────────────────────────
2. PARAMETER SELECTION
────────────────────────────────────────────────────────────

ELBOW PLOT
  What it shows: K-Means inertia (within-cluster sum of squares) vs number of clusters k.
  Why generate it: Heuristic for choosing k — look for an "elbow" where inertia stops
  dropping sharply.
  Selected k marker: When the pipeline's searched hyper-parameter is known (n_clusters for
  most partition models, n_components for GMM), that k is shown as a red circle on the
  curve and labelled "Selected k=…" in the legend.
  When to use: Partition-based models (K-Means, etc.) during or after search.

CALINSKI–HARABASZ PLOT
  What it shows: Calinski–Harabasz Index vs number of clusters k (K-Means scan).
  Why generate it: Higher values usually mean denser, better-separated clusters; the
  peak (or plateau) across k helps choose k alongside the elbow and silhouette.
  Selected k marker: Same red-circle "Selected k=…" marker as the Elbow plot when the
  pipeline's n_clusters / n_components is known.
  When to use: Partition-based models; compare with Final_Results CH for the chosen k.

DAVIES–BOULDIN PLOT
  What it shows: Davies–Bouldin Index vs number of clusters k (K-Means scan).
  Why generate it: Lower is better (less overlap / better compactness); look for a
  valley across k as a companion to elbow and Calinski–Harabasz.
  Selected k marker: Same red-circle "Selected k=…" marker as the Elbow plot when the
  pipeline's n_clusters / n_components is known.
  When to use: Partition-based models; compare with Final_Results DB for the chosen k.

GMM BIC / AIC PLOT
  What it shows: BIC and AIC vs number of Gaussian mixture components k, using the
  pipeline's selected covariance_type. Selected k is marked with a red circle on the
  curves (same style as Elbow) when n_components is known.
  Why generate it: Likelihood-based model-order selection — prefer a clear minimum
  (or elbow) on BIC (AIC is often similar but less strict). Complements Silhouette /
  the single BIC/AIC values already stored in Final_Results.
  When to use: Gaussian Mixture Model pipelines only.

DENDROGRAM
  What it shows: Hierarchical merge tree for Agglomerative Clustering, rebuilt with
  the pipeline's linkage method (ward / complete / average). Truncated for readability;
  a horizontal cut marks the selected n_clusters when known.
  Why generate it: See how clusters nest and where a natural cut for K might sit —
  complementary to Elbow / CH / DB which use a K-Means scan.
  When to use: Agglomerative Clustering pipelines only (Genie uses a different MST
  hierarchy and is not shown here).

k-DISTANCE GRAPH
  What it shows: Sorted k-nearest-neighbour distances for each point.
  Why generate it: DBSCAN eps tuning — choose eps at the "knee" of the k-distance curve.
  When to use: Density-based clustering (DBSCAN / OPTICS) pipelines.

OPTICS REACHABILITY
  What it shows: Reachability distance for points in OPTICS order. Valleys are dense
  regions (clusters); peaks are gaps or noise. Markers are tinted by saved cluster
  labels when available.
  Why generate it: Diagnoses how OPTICS extracted clusters from the density landscape
  (companion to xi / min_cluster_size tuning).
  When to use: OPTICS pipelines only.

HDBSCAN CONDENSED TREE
  What it shows: How clusters split as density increases (λ = 1 / distance, downward).
  Bar width is the number of points still in the cluster; circled branches are the
  clusters HDBSCAN selected, in the same colours as the other cluster plots.
  Why generate it: Explains which clusters were kept and how stable (long-lived) each is.
  When to use: HDBSCAN pipelines only (HDBSCAN has no eps, so no k-distance graph).

────────────────────────────────────────────────────────────
3. CLUSTER QUALITY DIAGNOSTICS (FOR A CHOSEN SOLUTION)
────────────────────────────────────────────────────────────

SILHOUETTE HISTOGRAM
  What it shows: Distribution of per-point silhouette coefficients.
  Why generate it: See whether most points have positive silhouette or a subset drags
  the average down.

SILHOUETTE KNIFE PLOT
  What it shows: Per-cluster silhouette coefficients sorted within each cluster.
  Why generate it: Compare cohesion across clusters — wide thin clusters may have
  mixed quality.

CORE / BORDER / NOISE
  What it shows: 2D PCA projection coloured by density role — Core (dense enough),
  Border (in a cluster but not core), and Noise (label −1). HDBSCAN uses membership
  strength (>= 0.5 = Core); OPTICS has no single-radius core points, so its points are
  shown as Clustered or Noise.
  Why generate it: Explains density structure beyond cluster id colouring — e.g. solid
  cores vs thin borders, or too much noise from strict eps / min_samples.
  When to use: DBSCAN and OPTICS pipelines (button hidden for other models).

────────────────────────────────────────────────────────────
4. CLUSTER PROFILING
────────────────────────────────────────────────────────────

CLUSTER SIZES
  What it shows: Bar chart of point counts per cluster (including DBSCAN noise bar).
  When there are 2–12 clusters, a pie chart of cluster shares is shown below
  the bars (same pattern as Class Distribution in multi-class classification).
  Why generate it: Quick check for balanced vs dominated solutions.

CLUSTER PROFILE HEATMAP
  What it shows: How each cluster's mean differs from the overall mean, per feature,
  in units of the feature's overall standard deviation, so features with different
  units are comparable (0 = overall mean; the scale is capped at ±3 SD). Raw cluster
  means are written in the cells when the grid is small enough to read.
  Why generate it: Interpret what each cluster represents in feature space — essential
  for actionable segmentation.

SAMPLE CLUSTERED HEATMAP
  What it shows: A genomics-style heatmap with features as rows (feature names
  on the right) and samples as columns, ordered by predicted cluster. Cluster
  names are written along the bottom X-axis under each sample block. Color is
  the column-wise z-scored feature value (clipped to ±2). A top colour strip
  marks each sample's cluster. Label / ground-truth columns are excluded.
  With more than 60 features, the 60 that best separate the clusters (eta²,
  independent of units) are shown.
  Agglomerative Clustering adds a top dendrogram over samples (pipeline linkage)
  and, when enough features are present, a left dendrogram over features — both
  drawn larger with thicker, colour-cut branches for readability.
  Other models keep samples sorted by cluster label without a sample dendrogram.
  Why generate it: See feature patterns across samples within and between clusters —
  common in genomics / single-cell style reports.
  When to use: After shortlisting a pipeline; contrasts with Cluster Profile Heatmap
  (means only). Excluded from side-by-side Compare (too large).

PARALLEL COORDINATES PLOT
  What it shows: Cluster-centroid profiles across up to 6 features, those that best
  separate the clusters (eta², share of a feature's variance explained by cluster).
  Why generate it: Compare how cluster centres differ across many features at once.

BOX PLOT / VIOLIN PLOT (BY FEATURE)
  What they show: Per-feature value distributions split by cluster, for up to 8
  features: those that best separate the clusters (eta², as in Parallel Coordinates).
  Why generate them: Detailed view of which features drive separation for individual
  variables.

VOLCANO PLOT
  What it shows: EnhancedVolcano-style scatter — for each feature, the effect size
  Cohen's d (x-axis) vs −Log10 FDR-adjusted p-value (y-axis).
  Cohen's d = difference in means divided by the pooled standard deviation (the
  standardized mean difference); positive = higher in the selected cluster.
  About 0.2 small, 0.5 medium, 0.8 large. Unlike a log2 fold change, it is valid for
  features with zero or negative values (binary flags, z-scores, differences).
  Point colours:
    • grey NS — neither threshold
    • green Cohen's d — |d| ≥ cutoff only (default cutoff = 0.5)
    • blue padj — FDR p ≤ cutoff only (default 0.05)
    • red padj & Cohen's d — both thresholds (the strongest 12 are labelled)
  Comparison modes (toolbar):
    • One vs Rest — cluster A vs all other non-noise points
    • A vs B — cluster A vs one other cluster
    • A vs Selected — cluster A vs a chosen subset (e.g. C9 vs C0, C1, C2)
  Test: Mann–Whitney U per feature, Benjamini–Hochberg FDR across all numeric features.
  Why generate it: Rank which features most distinguish a cluster (biomarker-style view).
  When to use: After shortlisting a pipeline; companion to box/violin and profile heatmap.
  Excluded from side-by-side Compare (comparison controls are single-pipeline).

────────────────────────────────────────────────────────────
COMPARE CLUSTERING PLOTS (MULTIPLE PIPELINES)
────────────────────────────────────────────────────────────
Select several pipeline combinations and open the same plot type for each.

Side-by-side comparison: Most plot types show one panel per pipeline.

Use Compare when you have shortlisted candidates and want to see which pipeline
produces cleaner separation or more balanced clusters — without returning to the
full search grid.

────────────────────────────────────────────────────────────
QUICK GUIDE — WHICH PLOT TO OPEN?
────────────────────────────────────────────────────────────
  Goal                              | Start with
  ----------------------------------|----------------------------------
  Visual separation check           | PCA or UMAP scatter
  Non-linear structure              | t-SNE or UMAP scatter
  Choose k (K-Means)                | Elbow plot
  Tune DBSCAN eps                   | k-Distance graph
  Density structure (DBSCAN/OPTICS) | Core / Border / Noise
  OPTICS cluster extraction         | OPTICS reachability
  HDBSCAN cluster selection         | HDBSCAN condensed tree
  Cluster balance                   | Cluster sizes
  Choose k (partition models)       | Elbow + Calinski–Harabasz + Davies–Bouldin
  Choose k (GMM)                    | GMM BIC / AIC plot
  Hierarchical cut (Agglomerative)  | Dendrogram
  Metric quality detail             | Silhouette histogram / knife plot
  Business interpretation           | Cluster profile / sample clustered heatmap
  Differentially expressed features | Volcano plot (one vs rest or A vs B)
  Compare finalists                 | Pipelines Comparison (side by side)

────────────────────────────────────────────────────────────
NOTES
────────────────────────────────────────────────────────────
• Search never writes diagnostic PNGs; open each plot type live from assignments /
  transformed features / profiles CSVs.
• Box, violin, Sample Clustered Heatmap, and Volcano Plot are excluded from
  side-by-side multi-pipeline compare (too wide / comparison-specific); use
  single-pipeline view for those.
• For numeric definitions of Silhouette, Calinski–Harabasz, and Davies–Bouldin, see
  Metric Explanations in the Clustering Results section.
"""


def get_clustering_visualization_plot_explanations() -> str:
    """Return the full plot-explanations text for the Visualization section dialog."""
    return CLUSTERING_VISUALIZATION_PLOT_EXPLANATIONS
