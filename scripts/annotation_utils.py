import scanpy as sc
import pandas as pd
import celltypist
import os
import numpy as np
import matplotlib.pyplot as plt
import time

from collections import Counter
    

# Clean the AnnData object before running CellTypist
def prepare_adata_for_celltypist(adata):
    """
    Clean AnnData object to remove duplicate indices before CellTypist annotation
    """
    # Make a copy to avoid modifying the original
    adata_clean = adata.copy()
    
    # 1. Make gene names unique
    print("Making gene names unique...")
    adata_clean.var_names_make_unique()
    
    # 2. Make cell names unique if needed
    print("Making cell names unique...")
    adata_clean.obs_names_make_unique()
    
    # 3. Check for any remaining duplicates
    gene_dups = adata_clean.var_names.duplicated().sum()
    cell_dups = adata_clean.obs_names.duplicated().sum()
    
    print(f"After cleaning: {gene_dups} duplicate genes, {cell_dups} duplicate cells")
    
    # 4. Ensure X is not sparse if it causes issues
    if hasattr(adata_clean.X, 'toarray'):
        print("Converting sparse matrix to dense...")
        adata_clean.X = adata_clean.X.toarray()
    
    return adata_clean




def map_leiden_to_celltypist(adata, leiden_col='leiden', save_dir=''):
    """
    Map Leiden clusters to cell types using CellTypist predictions with proper ensemble handling
    
    Parameters:
    -----------
    adata : AnnData object
        The annotated data matrix with CellTypist predictions
    leiden_col : str
        Column name containing Leiden cluster assignments
    save_dir : str
        Directory to save results
    
    Returns:
    --------
    cluster_mapping : dict
        Dictionary mapping clusters to cell types
    """

    if save_dir and save_dir != "":
        os.makedirs(save_dir, exist_ok=True)
    
    # Get all CellTypist prediction columns (excluding confidence columns)
    celltypist_cols = [col for col in adata.obs.columns if col.startswith('celltypist_') and not col.endswith('_conf') and not col.endswith('_probs')]
    
    print(f"🔍 Found CellTypist columns: {celltypist_cols}")
    
    # Create mapping for each cluster
    cluster_mapping = {}
    cluster_summary = []
    
    for cluster in sorted(adata.obs[leiden_col].unique()):
        cluster_cells = adata.obs[adata.obs[leiden_col] == cluster]
        n_cells = len(cluster_cells)
        
        print(f"\n📊 CLUSTER {cluster} ({n_cells} cells):")
        print("-" * 40)
        
        cluster_info = {
            'cluster': cluster,
            'n_cells': n_cells
        }
        
        # Collect all predictions from all models for this cluster
        all_predictions = []
        
        for col in celltypist_cols:
            if col in cluster_cells.columns:
                # Get all predictions from this model for this cluster
                model_predictions = cluster_cells[col].tolist()
                all_predictions.extend(model_predictions)
                
                # Show individual model results for reference
                most_common = cluster_cells[col].value_counts().head(3)
                if len(most_common) > 0:
                    top_prediction = most_common.index[0]
                    top_count = most_common.values[0]
                    top_percentage = (top_count / n_cells) * 100
                    
                    print(f"  {col}:")
                    print(f"    Top: {top_prediction} ({top_count}/{n_cells} = {top_percentage:.1f}%)")
                    
                    # Store individual model results
                    cluster_info[col] = top_prediction
                    cluster_info[f'{col}_confidence'] = top_percentage
        
        # Now create ensemble prediction based on ALL predictions from ALL models
        if all_predictions:
            
            # Count occurrences of each cell type across all models
            ensemble_counter = Counter(all_predictions)
            total_predictions = len(all_predictions)
            
            # Calculate actual percentages based on ensemble
            ensemble_percentages = {
                cell_type: (count / total_predictions) * 100 
                for cell_type, count in ensemble_counter.items()
            }
            
            # Sort by ensemble percentage
            sorted_ensemble = sorted(ensemble_percentages.items(), key=lambda x: x[1], reverse=True)
            
            # Create consensus label
            if len(sorted_ensemble) >= 2:
                primary_type, primary_pct = sorted_ensemble[0]
                secondary_type, secondary_pct = sorted_ensemble[1]
                
                # If secondary type has >20% in the ensemble, include it
                if secondary_pct > 20 or primary_pct < 60:
                    consensus_label = f"{primary_type} ({primary_pct:.1f}%) + {secondary_type} ({secondary_pct:.1f}%)"
                else:
                    consensus_label = f"{primary_type} ({primary_pct:.1f}%)"
            else:
                primary_type, primary_pct = sorted_ensemble[0]
                consensus_label = f"{primary_type} ({primary_pct:.1f}%)"
            
            # Store ensemble results
            cluster_info['ensemble_primary'] = sorted_ensemble[0][0]
            cluster_info['ensemble_primary_pct'] = sorted_ensemble[0][1]
            if len(sorted_ensemble) > 1:
                cluster_info['ensemble_secondary'] = sorted_ensemble[1][0]
                cluster_info['ensemble_secondary_pct'] = sorted_ensemble[1][1]
            
            cluster_mapping[cluster] = consensus_label
            
            print(f"    🎯 ENSEMBLE RESULT: {consensus_label}")
            print(f"    📊 Full ensemble distribution:")
            for cell_type, pct in sorted_ensemble[:5]:  # Show top 5
                print(f"      {cell_type}: {pct:.1f}%")
        else:
            cluster_mapping[cluster] = 'Unknown'
            print(f"    🎯 ENSEMBLE RESULT: Unknown (no predictions)")
        
        cluster_summary.append(cluster_info)
    
    # Add the final mapping to the AnnData object
    adata.obs['cell_type_consensus'] = adata.obs[leiden_col].map(cluster_mapping)
    
    # Create summary DataFrame
    summary_df = pd.DataFrame(cluster_summary)
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(24, 20))
    
    # 1. Leiden clusters
    sc.pl.umap(adata, color=leiden_col, ax=axes[0,0], show=False, frameon=False, 
               title='Original Leiden Clusters', size=DOT_SIZE)
    
    # 2. Consensus cell types
    sc.pl.umap(adata, color='cell_type_consensus', ax=axes[0,1], show=False, frameon=False,
               title='Consensus Cell Types (Ensemble)', size=DOT_SIZE, legend_loc='right margin',
               legend_fontsize=8, legend_fontoutline=1)
    
    # 3. Cluster sizes
    cluster_sizes = adata.obs[leiden_col].value_counts().sort_index()
    cluster_sizes.plot(kind='bar', ax=axes[1,0])
    axes[1,0].set_title('Cluster Sizes')
    axes[1,0].set_xlabel('Cluster')
    axes[1,0].set_ylabel('Number of Cells')
    
    # 4. Cell type distribution
    cell_type_counts = adata.obs['cell_type_consensus'].value_counts()
    cell_type_counts.plot(kind='bar', ax=axes[1,1])
    axes[1,1].set_title('Cell Type Distribution (Ensemble)')
    axes[1,1].set_xlabel('Cell Type')
    axes[1,1].set_ylabel('Number of Cells')
    axes[1,1].tick_params(axis='x', rotation=90)
    
    plt.tight_layout()
    
    if save_dir and save_dir != "":
        plt.savefig(f'{save_dir}/leiden_to_celltypist_mapping_ensemble.png', dpi=300, bbox_inches='tight')
        
        # Save summary
        summary_df.to_csv(f'{save_dir}/cluster_celltypist_summary_ensemble.csv', index=False)
        
        # Save final mapping with detailed ensemble information
        mapping_details = []
        for cluster_info in cluster_summary:
            cluster = cluster_info['cluster']
            
            # Create detailed prediction string
            individual_predictions = []
            for col in celltypist_cols:
                if col in cluster_info:
                    individual_predictions.append(f"{col}: {cluster_info[col]} ({cluster_info.get(f'{col}_confidence', 0):.1f}%)")
            
            mapping_details.append({
                'Cluster': cluster,
                'Ensemble_Label': cluster_mapping[cluster],
                'N_Cells': cluster_info['n_cells'],
                'Ensemble_Primary': cluster_info.get('ensemble_primary', 'Unknown'),
                'Ensemble_Primary_Pct': cluster_info.get('ensemble_primary_pct', 0),
                'Ensemble_Secondary': cluster_info.get('ensemble_secondary', 'None'),
                'Ensemble_Secondary_Pct': cluster_info.get('ensemble_secondary_pct', 0),
                'Individual_Model_Predictions': '; '.join(individual_predictions)
            })
        
        mapping_df = pd.DataFrame(mapping_details)
        mapping_df.to_csv(f'{save_dir}/leiden_to_celltype_mapping_ensemble_detailed.csv', index=False)
        
        print(f"\n💾 Results saved to {save_dir}")
    
    plt.show()
    
    # Print final summary
    print(f"\n📈 FINAL ENSEMBLE SUMMARY:")
    print("=" * 60)
    print(f"Total clusters: {len(cluster_mapping)}")
    print(f"Unique cell type labels: {len(set(cluster_mapping.values()))}")
    print(f"\nEnsemble cell type distribution:")
    for cell_type, count in cell_type_counts.items():
        print(f"  {cell_type}: {count} cells")
    
    return cluster_mapping, summary_df


def plot_volcano(adata, group, n_genes=20, save=False, output_dir='../figures/de/'):

    if save and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Get results from the DE analysis
    genes = adata.uns['rank_genes_groups']['names'][group]
    log2fc = adata.uns['rank_genes_groups']['logfoldchanges'][group]
    pvals = adata.uns['rank_genes_groups']['pvals'][group]
    padjs = adata.uns['rank_genes_groups']['pvals_adj'][group]
    
    # Create a volcano plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot all points
    ax.scatter(-np.log10(pvals), log2fc, s=4, alpha=0.5, color='gray')
    
    # Highlight top genes
    top_indices = np.argsort(padjs)[:n_genes]
    top_genes = genes[top_indices]
    
    ax.scatter(-np.log10(pvals[top_indices]), log2fc[top_indices], 
               s=30, color='red', alpha=0.8)
    
    # Add labels for top genes
    for i, gene in enumerate(top_genes):
        ax.text(-np.log10(pvals[top_indices][i]), log2fc[top_indices][i], 
                gene, fontsize=8, ha='center', va='bottom')
    
    # Add significance thresholds
    ax.axhline(y=1, color='blue', linestyle='--', alpha=0.5)  # log2FC = 1
    ax.axhline(y=-1, color='blue', linestyle='--', alpha=0.5)  # log2FC = -1
    ax.axvline(x=-np.log10(0.05), color='blue', linestyle='--', alpha=0.5)  # padj = 0.05
    
    # Customize plot
    ax.set_xlabel('-log10(p-value)')
    ax.set_ylabel('log2 fold change')
    ax.set_title(f'Differentially Expressed Genes for Cluster {group}')
    plt.tight_layout()
    
    if save:
        plt.savefig(f"{output_dir}/volcano_cluster_{group}.png", dpi=300)
        plt.close()
    else:
        plt.show()



def multi_model_annotation(adata, models_list):
    """
    Run multiple CellTypist models and combine results
    """
    predictions_dict = {}
    
    for model_name in models_list:
        print(f"\n🔍 Running CellTypist with model: {model_name}")
        
        try:
            t_start = time.time()
            
            # Run prediction with the specific model
            predictions = celltypist.annotate(
                adata, 
                model=model_name,
                majority_voting=True,  # Use majority voting for robustness
                over_clustering='leiden'  # Use existing leiden clustering
            )
            
            t_end = time.time()
            print(f"✅ Time elapsed: {t_end - t_start:.2f} seconds")
            
            # Store results
            predictions_dict[model_name] = predictions
            
            # Add predictions to adata
            model_short = model_name.replace('.pkl', '').replace('_', '')
            adata.obs[f'celltypist_{model_short}'] = predictions.predicted_labels['predicted_labels']
            adata.obs[f'celltypist_{model_short}_conf'] = predictions.predicted_labels['conf_score']
            
        except Exception as e:
            print(f"❌ Error with model {model_name}: {e}")
            continue
    
    return predictions_dict


