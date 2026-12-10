"""Frozen tables for opening sessions recorded before skills declared their own facts.

Version 1 sessions predate two things the executor now records with every commit: which artifact
is a tool's matrix output, and the scope of each fact root it wrote. Migrating such a session
replays its history, and that history can only be read with the vocabulary it was written in.
These tables are that vocabulary. They describe the past and must never grow: anything new is
declared by the skill that owns it, in its capability.yaml.
"""

from __future__ import annotations

FACT_SCOPES: dict[str, str] = {
    "analysis": "node",
    "annotation": "node",
    "batch": "node",
    "cell_qc": "node",
    "cluster_qc": "node",
    "doublets": "node",
    "finalization": "node",
    "group_gene_ranking": "node",
    "custom_analysis": "session",
    "dataset": "session",
    "dataset_contents": "session",
    "gene_conversion": "session",
    "reference_runs": "session",
}

PRIMARY_MATRIX_OUTPUTS: dict[tuple[str, str], str] = {
    ("cellbender-background-removal", "remove_ambient_background"): "cellbender-filtered-output",
    ("celltypist-annotation", "run_celltypist_annotation"): "celltypist-annotated-anndata",
    ("cluster-qc", "evaluate_cluster_qc"): "cluster-qc-filtered-raw-counts",
    ("dimensionality-reduction", "compute_single_cell_pca"): "pca-anndata",
    ("dimensionality-reduction", "build_single_cell_neighbors"): "neighbors-anndata",
    ("dimensionality-reduction", "compute_single_cell_umap"): "umap-anndata",
    ("doublet-evidence", "evaluate_doublet_evidence"): "doublet-annotated-anndata",
    ("doublet-evidence", "review_doublet_evidence"): "doublet-filtered-raw-counts",
    ("expression-preprocessing", "normalize_single_cell_expression"): "log-normalized-anndata",
    ("expression-preprocessing", "select_highly_variable_genes"): "hvg-anndata",
    ("finalize-analysis", "finalize_analysis"): "final-annotated-anndata",
    ("inspect-dataset", "convert_gene_ids"): "gene-symbols",
    ("scimilarity-annotation", "run_scimilarity_annotation"): "scimilarity-annotated-anndata",
    ("scvi-integration", "train_scvi_latent"): "scvi-latent-anndata",
    ("single-cell-clustering", "cluster_single_cells"): "clustered-anndata",
    ("single-cell-clustering", "rank_single_cell_groups"): "ranked-groups-anndata",
    ("single-cell-counts", "materialize_count_matrix"): "count-ready-anndata",
    ("single-cell-qc", "calculate_single_cell_qc"): "qc-anndata",
    ("single-cell-qc", "filter_single_cells"): "qc-anndata",
    ("single-cell-qc", "filter_single_cell_genes"): "gene-filtered-anndata",
}


def output_alias(
    category: str, artifact_name: str, relative_path: str, tool_name: str
) -> str | None:
    """The outputs-folder alias of an artifact recorded before skills declared aliases."""

    value = f"{artifact_name} {relative_path}".lower().replace("_", "-")
    is_h5ad = relative_path.lower().endswith(".h5ad")
    if category == "data":
        if (
            "final-annotated" in value
            or ("finalize-analysis" in value and is_h5ad)
            or (tool_name == "export_anndata" and is_h5ad)
        ):
            return "final-annotated"
        return None
    for wanted_category, marker, alias in (
        ("reports", "analysis-notebook", "analysis-notebook"),
        ("reports", "analysis-report", "final-analysis-report"),
        ("tables", "final-labels", "final-labels"),
        ("code", "analysis-recipe", "analysis-recipe"),
    ):
        if category == wanted_category and marker in value:
            return alias
    return None
