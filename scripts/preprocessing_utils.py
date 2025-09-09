
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scanpy as sc
import torch
import scvi
import re
import logging
from tqdm import tqdm
import time


def setup_logging(log_file=None):
    """Setup logging configuration"""
    log_format = '%(asctime)s - %(levelname)s - %(message)s'
    
    if log_file:
        logging.basicConfig(
            level=logging.INFO,
            format=log_format,
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
    else:
        logging.basicConfig(level=logging.INFO, format=log_format)


def extract_sample_name(filepath):
    """
    Extract sample name in format 'sample_XXXX' from various file naming patterns.
    
    Examples:
    - sample_0091_cellbender_output_filtered.h5 -> sample_0091
    - sample_0029A_filtered_feature_bc_matrix.h5 -> sample_0029A
    - sample_0029_merged_cellbender_output_filtered.h5 -> sample_0029_merged
    """
    filename = os.path.basename(filepath)
    
    # Use regex to find pattern: sample_ followed by digits and optional letters/underscores
    # This will capture sample_0091, sample_0029A, sample_0029_merged, etc.
    match = re.match(r'(sample_\d+[A-Za-z]*(?:_merged)?)', filename)
    
    if match:
        return match.group(1)
    else:
        # Fallback: split on first underscore after removing extension
        base_name = filename.split('.')[0]
        parts = base_name.split('_')
        if len(parts) >= 2 and parts[0] == 'sample':
            return f"{parts[0]}_{parts[1]}"
        return base_name


def update_cell_gene_counts(cell_count_tracker, gene_count_tracker, 
                            step_name, adata, sample_name):
    """
    Update the cell and gene count trackers for a specific processing step.
    """
    
    cell_count_tracker.loc[step_name, sample_name] = adata.n_obs
    gene_count_tracker.loc[step_name, sample_name] = adata.n_vars

    return cell_count_tracker, gene_count_tracker


def train_model_for_doublets(_adata, sample_name, models_dir="../models"):
    """
    Identify doublets in the AnnData object using scVI's SOLO model.
    
    Parameters:
    - _adata: AnnData object containing the data.
    
    Returns:
    - doublets: DataFrame containing the predictions and differences for doublets.

    """

    scvi.model.SCVI.setup_anndata(_adata)
    
    vae = scvi.model.SCVI(_adata)
    vae.train(batch_size=2048)
    
    solo = scvi.external.SOLO.from_scvi_model(vae)
    solo.train()

            
    # Save models if requested
    if models_dir and models_dir != "":
        
        save_dir = os.path.join(models_dir, sample_name)
        os.makedirs(save_dir, exist_ok=True)
        
        vae.save(os.path.join(save_dir, "vae_model"),
                 prefix=f"vae_{sample_name}",
                 save_anndata=True,
                 overwrite=True)
        
        solo.save(os.path.join(save_dir, "solo_model"), 
                  prefix=f"solo_{sample_name}", 
                  save_anndata=True, 
                  overwrite=True)
        
        print(f"Models saved to {save_dir}")
    
    return vae, solo



def label_doublets(_adata, solo, threshold=0.5):
    """
    Remove doublets from the AnnData object based on a threshold.
    
    Parameters:
    - _adata: AnnData object containing the data.
    - threshold: float, the difference threshold to classify doublets.
    
    Returns:
    - _adata: AnnData object with doublets removed.
    """

    df = solo.predict()
    df['prediction'] = solo.predict(soft=False)
    df['dif'] = df.doublet - df.singlet

    doublets = df[(df.prediction == 'doublet') & (df.dif > threshold)]
    
    return df, doublets


def assign_metadata(_adata, row, doublets):
    
    _adata.obs['Sample'] = row['Sample_Name']     

    _adata.obs['sample_id'] = row['sample_id'] 
    _adata.obs['gemx_batch'] = row['gemx_batch'] 
    _adata.obs['seq_run'] = row['seq_run'] 

    _adata.obs['procedure'] = row['procedure'] 
    _adata.obs['t2d_status'] = row['t2d_status'] 

    _adata.obs['doublet'] = _adata.obs.index.isin(doublets.index)

    return _adata


def has_files_in_directory(directory_path):
    """Check if directory exists and contains files"""
    if os.path.exists(directory_path) and os.path.isdir(directory_path):
        files = os.listdir(directory_path)
        return len(files) > 0
    return False


def preprocess_sample(row, cell_count_tracker=pd.DataFrame(),
                      gene_count_tracker=pd.DataFrame(), 
                      remove_doublets=True,
                      show_distribution=False,
                      models_dir="../models/data_source_output",
                      figs_dir="../figures/data_source_output/", 
                      log_file=None):

    if log_file:
        setup_logging(log_file)

    start_time = time.time()
    sample_name = row['Sample_Name']
    
    logging.info(f"Starting processing of sample {sample_name}")
    
    h5_file = row['h5_file_path']

    vae_model_dir = f"{models_dir}/{sample_name}/vae_model"
    solo_model_dir = f"{models_dir}/{sample_name}/solo_model"

    figures_dir = f"{figs_dir}/{sample_name}"
    os.makedirs(figures_dir, exist_ok=True)

    doublets_label = (
        "doublets_removed" if remove_doublets else "no_doublets_removed"
    )

    if remove_doublets:
        print("Removing doublets...")
    
        _adata = sc.read_10x_h5(h5_file)

        sc.pp.filter_genes(_adata, min_cells=10, inplace=True)

        sc.pp.highly_variable_genes(_adata, n_top_genes=3000, 
                                    subset=True, 
                                    flavor='seurat_v3')

        sc.pp.filter_cells(_adata, min_counts=10, inplace=True)

        if show_distribution:
            sc.pl.violin(_adata, 
                         ['n_genes_by_counts', 'total_counts', 'pct_counts_mt'], 
                         jitter=0.4, multi_panel=True)
    
        print(f"Finding doublets in {sample_name}...")

        if has_files_in_directory(vae_model_dir) and has_files_in_directory(solo_model_dir):

            print(f"Model exists in {vae_model_dir} and {solo_model_dir}. Loading model...")
            # Load model
            vae = scvi.model.SCVI.load(vae_model_dir, 
                                       prefix=f"vae_{sample_name}")

            _adata_solo = sc.read_h5ad(f"{solo_model_dir}/solo_{sample_name}adata.h5ad")
            solo = scvi.external.SOLO.load(solo_model_dir, 
                                           prefix=f"solo_{sample_name}", 
                                           adata=_adata_solo)

        else: 

            print(f"Model does not exist in {vae_model_dir} or {solo_model_dir}. Training new model...")
            vae, solo = train_model_for_doublets(_adata, sample_name,  
                                             models_dir=models_dir)

        plot_training_history(solo.history, 
                              sample_name=row['Sample_Name'],
                              save_dir=figures_dir)

        df, doublets = label_doublets(_adata, solo, threshold=0.5)
    
    else:
        doublets = None

    with tqdm(total=8, desc=f"Processing {sample_name}") as pbar:


        _adata = sc.read_10x_h5(h5_file)
        _adata.var_names_make_unique()
        
        print(f"NUMBER OF CELLS IN {sample_name}: {_adata.n_obs}\n")

        cell_count_tracker, gene_count_tracker = update_cell_gene_counts(cell_count_tracker, gene_count_tracker, 
                                                                        "raw", _adata, sample_name)


        _adata = assign_metadata(_adata, row, doublets)

        _adata = _adata[~_adata.obs.doublet]
        cell_count_tracker, gene_count_tracker = update_cell_gene_counts(cell_count_tracker, gene_count_tracker, 
                                                                        "doublets_removal", _adata, sample_name)

        sc.pp.filter_cells(_adata, min_genes=200) # get rid of cells with fewer than 200 genes
        cell_count_tracker, gene_count_tracker = update_cell_gene_counts(cell_count_tracker, gene_count_tracker, 
                                                                        "filter_genes", _adata, sample_name)

        sc.pp.highly_variable_genes(_adata, n_top_genes=3000, subset=True, span=1, flavor='seurat_v3', )
        cell_count_tracker, gene_count_tracker = update_cell_gene_counts(cell_count_tracker, gene_count_tracker, 
                                                                        "highly_variable_genes", _adata, sample_name)

        sc.pp.filter_genes(_adata, min_cells=3)   # get rid of genes that are found in fewer than 3 cells
        cell_count_tracker, gene_count_tracker = update_cell_gene_counts(cell_count_tracker, gene_count_tracker, 
                                                                        "filter_cells", _adata, sample_name)

        _adata.var['mt'] = _adata.var_names.str.startswith('MT-')

        sc.pp.calculate_qc_metrics(_adata, qc_vars=['mt'], 
                                percent_top=None, log1p=False, inplace=True)

        print(f"Before filtering, {sample_name} has {_adata.n_obs} cells and {_adata.n_vars} genes.")

        sc.pl.violin(_adata, 
                    ['n_genes_by_counts', 'total_counts', 'pct_counts_mt'], 
                    jitter=0.4, 
                    multi_panel=True, 
                    save=f"_preprocessed_{sample_name}_qc_metrics_{doublets_label}.png")

        upper_lim = np.quantile(_adata.obs.n_genes_by_counts.values, .98)

        _adata = _adata[_adata.obs.n_genes_by_counts < upper_lim]
        cell_count_tracker, gene_count_tracker = update_cell_gene_counts(cell_count_tracker, gene_count_tracker, 
                                                                        "upper_lim_outliers", _adata, sample_name)

        _adata = _adata[_adata.obs.n_genes_by_counts > 10]
        cell_count_tracker, gene_count_tracker = update_cell_gene_counts(cell_count_tracker, gene_count_tracker, 
                                                                        "lower_lim_outliers", _adata, sample_name)
        
        _adata = _adata[_adata.obs.pct_counts_mt < 1]
        cell_count_tracker, gene_count_tracker = update_cell_gene_counts(cell_count_tracker, gene_count_tracker, 
                                                                        "mitochondrial_cells_removal", _adata, sample_name)

        print(f"After filtering, {sample_name} has {_adata.n_obs} cells and {_adata.n_vars} genes.")

        sc.pl.violin(_adata, 
                    ['n_genes_by_counts', 'total_counts', 'pct_counts_mt'], 
                    jitter=0.4, 
                    multi_panel=True, 
                    save=f"_postprocessed_{row['Sample_Name']}_qc_metrics_{doublets_label}.png")


        os.rename(f"figures/violin_preprocessed_{row['Sample_Name']}_qc_metrics_{doublets_label}.png",
                f"{figures_dir}/violin_preprocessed_{row['Sample_Name']}_qc_metrics_{doublets_label}.png"
                )


        os.rename(f"figures/violin_postprocessed_{row['Sample_Name']}_qc_metrics_{doublets_label}.png",
                f"{figures_dir}/violin_postprocessed_{row['Sample_Name']}_qc_metrics_{doublets_label}.png"
                )

        plt.close('all')
    
    processing_time = time.time() - start_time
    logging.info(f"Completed processing {sample_name} in {processing_time/60:.1f} minutes")
    

    return _adata, cell_count_tracker, gene_count_tracker



def plot_training_history(history, sample_name="sample_A", save_dir=None):

    plt.figure(figsize=(10, 5))
    plt.plot(history['train_loss_epoch'], label='Train Loss')
    plt.plot(history['validation_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Training and Validation Loss {sample_name}')
    plt.legend()
    plt.grid()

    if save_dir and save_dir != "":
        
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(f'{save_dir}/{sample_name}_training_history.png', dpi=300, bbox_inches='tight')

        print(f"Figure saved as '{sample_name}_training_history.png' in {save_dir}")

    plt.show()
    
    

def check_gpu_memory():
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory allocated: {torch.cuda.memory_allocated(0)/1e9:.2f} GB")
        print(f"Memory reserved: {torch.cuda.memory_reserved(0)/1e9:.2f} GB")
        print(f"Max memory allocated: {torch.cuda.max_memory_allocated(0)/1e9:.2f} GB")
    else:
        print("No GPU available")