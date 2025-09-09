import os
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import numpy as np





def get_top_genes_per_cluster(adata, n_genes=10, padj_threshold=0.05):
    """
    Extract top genes per cluster from rank_genes_groups results
    Only includes genes with significant adjusted p-values
    
    Parameters:
    -----------
    adata : AnnData object
        The annotated data matrix with rank_genes_groups results
    n_genes : int
        Number of top genes to extract per cluster
    padj_threshold : float
        Adjusted p-value threshold for significance (default: 0.05)
    
    Returns:
    --------
    summary_df : pd.DataFrame
        DataFrame with top significant genes per cluster
    """
    
    # Get the results from the DE analysis
    result = sc.get.rank_genes_groups_df(adata, group=None)
    
    # Create summary for each cluster
    cluster_summaries = []
    
    for cluster in result['group'].unique():
        cluster_data = result[result['group'] == cluster].copy()
        
        # Filter by adjusted p-value significance
        significant_genes = cluster_data[cluster_data['pvals_adj'] < padj_threshold]
        
        if len(significant_genes) == 0:
            print(f"⚠️  No significant genes found for cluster {cluster} at padj < {padj_threshold}")
            continue
        
        # Sort by logfoldchanges (decreasing) - most upregulated first
        significant_genes = significant_genes.sort_values('logfoldchanges', ascending=False)
        
        # Get top n genes
        top_genes = significant_genes.head(n_genes)
        
        # Add cluster info
        top_genes['cluster'] = cluster
        top_genes['rank'] = range(1, len(top_genes) + 1)
        
        cluster_summaries.append(top_genes)
        
        print(f"📈 Cluster {cluster}: {len(significant_genes)} significant genes, showing top {len(top_genes)}")
    
    if not cluster_summaries:
        print("❌ No significant genes found in any cluster!")
        return pd.DataFrame()
    
    # Combine all clusters
    summary_df = pd.concat(cluster_summaries, ignore_index=True)
    
    # Select and reorder columns
    summary_df = summary_df[['cluster', 'rank', 'names', 'logfoldchanges', 
                           'pvals', 'pvals_adj', 'scores']]
    
    return summary_df



# Create a function to perform DE analysis by cell type between conditions
def de_analysis_by_cell_type(adata, cell_type_col='leiden', condition_col='t2d_status',
                            method='wilcoxon', n_genes=25):
    """
    Perform differential expression analysis for each cell type between conditions
    
    Parameters:
    -----------
    adata : AnnData object
        The annotated data matrix
    cell_type_col : str
        Column name in adata.obs containing cell type annotations
    condition_col : str
        Column name in adata.obs containing condition information
    method : str
        Statistical method for DE analysis
    n_genes : int
        Number of top genes to return
    
    Returns:
    --------
    results_dict : dict
        Dictionary with DE results for each cell type
    """
    results_dict = {}
    
    for cell_type in adata.obs[cell_type_col].unique():
        # Subset to this cell type
        subset = adata[adata.obs[cell_type_col] == cell_type]
        
        if len(subset.obs[condition_col].unique()) < 2:
            print(f"Skipping {cell_type} - only one condition present")
            continue
            
        print(f"Analyzing cell type: {cell_type}")
        
        # Run DE
        sc.tl.rank_genes_groups(subset, condition_col, method=method)
        
        # Store results
        results = {}
        for condition in subset.obs[condition_col].unique():
            if condition in subset.uns['rank_genes_groups']['names'].dtype.names:
                de_results = pd.DataFrame({
                    'names': subset.uns['rank_genes_groups']['names'][condition],
                    'logfoldchanges': subset.uns['rank_genes_groups']['logfoldchanges'][condition],
                    'pvals': subset.uns['rank_genes_groups']['pvals'][condition],
                    'pvals_adj': subset.uns['rank_genes_groups']['pvals_adj'][condition]
                })
                results[condition] = de_results.head(n_genes)
                
        results_dict[cell_type] = results
    
    return results_dict



# Create a function to visualize results
def visualize_de_results(adata, de_results, output_dir='../figures/de_by_cell_type/'):
    """Plot DE results for each cell type"""

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for cell_type, results in de_results.items():
        for condition, df in results.items():
            # Get top 10 genes
            top_genes = df.head(10)['names'].tolist()
            
            # Plot violin plots for these genes
            fig, axes = plt.subplots(2, 5, figsize=(20, 8))
            axes = axes.flatten()
            
            for i, gene in enumerate(top_genes):
                if i < len(axes):
                    sc.pl.violin(adata[adata.obs['leiden'] == cell_type], 
                                keys=[gene], 
                                groupby='t2d_status',
                                ax=axes[i],
                                show=False)
            
            plt.tight_layout()
            plt.savefig(f"{output_dir}/cluster_{cell_type}_{condition}_de_genes.png", dpi=300)
            plt.close()
