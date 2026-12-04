# EpiZoo

## A DNA sequence-aware foundation model for cross-species single-cell epigenomics

<p align="center">
  <img src="https://raw.githubusercontent.com/likeyi19/EpiZoo/main/inst/model.png" width="700" alt="EpiZoo model overview">
</p>

Single-cell epigenomic atlases characterize chromatin regulatory landscapes across diverse biological contexts, providing an opportunity to capture the full spectrum of cellular diversity in these atlases. However, current models remain largely confined to individual species by genomic coordinate dependence and overlook regulatory information encoded in DNA sequences.

**EpiZoo** is a DNA sequence-aware foundation model for cross-species single-cell epigenomics.

EpiZoo integrates:

-   DNA-encoded regulatory information
-   Sequence-independent epigenomic context
-   Accessibility-based importance

to build a unified representation space for single-cell epigenomics and enable cross-species regulatory analysis.

## Model architecture

EpiZoo converts single-cell ATAC-seq profiles into compact **cell sentences** composed of accessible cCRE tokens.

The model contains three core modules:

### DNA sequence-aware embedding module

For each cCRE token:

``` text
token embedding = sequence embedding + identity embedding + rank embedding
```

The sequence-to-embedding anchoring module (SEAM) encodes the underlying DNA sequence of each cCRE to provide regulatory priors and reduce dependence on species-specific genomic coordinates. The learnable identity embedding captures sequence-independent epigenomic context. The rank embedding encodes the importance of each accessible cCRE according to its TF-IDF ranking.

### Mixture-of-experts (MoE) transformer

The MoE transformer captures long-range co-accessibility patterns while allowing different experts to specialize in regulatory heterogeneity associated with species, tissues and cell types.

### Species-specific signal decoders

Species-specific decoders reconstruct accessibility landscapes and support signal prediction and imputation.

## Pretraining on Omni-scATAC

EpiZoo is pretrained on Omni-scATAC, a manually curated multi-species scATAC-seq corpus.

| Feature | Description |
| --- | --- |
| Species | Human and mouse |
| Cells | ~20.9 million |
| Datasets | 42 public datasets |
| Biological contexts | >30 tissues and cell lines |
| Model size | ~2.6 billion parameters |

## Capabilities

### Cell embedding extraction

EpiZoo generates informative cell embeddings for:

-   cell clustering
-   feature extraction
-   trajectory analysis

### Cell type annotation

EpiZoo enables robust cell type annotation across tissues and independent datasets.

### Data imputation

EpiZoo reconstructs missing accessibility signals and improves downstream analysis of sparse scATAC-seq data.

## Cross-species foundation modeling

The sequence-aware design enables adaptation to species beyond human and mouse.

Demonstrated adaptations include:

-   macaque
-   zebrafish
-   fruit fly
-   maize

## EpiZoo-Evo: regulatory evolution across primates

EpiZoo-Evo enables joint analysis of human and macaque brain epigenomes by learning shared and divergent regulatory representations.

Applications:

-   cross-species cell comparison
-   conserved and divergent cCRE discovery
-   regulatory evolution analysis

## EpiZoo-Cancer

EpiZoo-Cancer combines DNA sequence modeling with cancer regulatory contexts to prioritize noncoding somatic mutations.

Applications:

-   regulatory mutation prioritization
-   cancer-specific interpretation

## Chromatin accessibility prediction

By combining SEAM-derived sequence embeddings with learned cell-type embeddings, EpiZoo predicts cell-type-specific chromatin accessibility from DNA sequences and supports nucleotide-level interpretation.

### Continuous genomic tracks

Install the sequence dependencies with `pip install -e ".[sequence]"`. Pass a
trained EpiZooSeq model with its fixed group embeddings and an indexed FASTA for
the queried assembly. The model's cell groups can come from a different species
than the reference DNA. Coordinates are zero-based and half-open.

```python
from epizoo.inference.track import (
    compare_genomic_track,
    predict_genomic_track,
    read_genomic_bigwig,
)

track = predict_genomic_track(model, reference_fasta, chrom, start, end,
                              group_indices=[group_index])
observed = read_genomic_bigwig(observed_bigwig, chrom, start, end)
metrics = compare_genomic_track(track["accessibility"][:, 0], observed)
```

The method comes from the original Figure 6e–f `genomic_loci_prediction.ipynb`
notebook (cells 0–1). By default, it places 2,114 bp windows every 100 bp starting
at the first queried base, pads contig boundaries with `N`, and averages the
forward and reverse-complement predictions. Each window mean contributes to the
half-open interval around its center with radius `window_size // 4` (528 bp at
the default width). The returned track averages these contributions at each base
and gives uncovered bases zero signal. The result also retains the window
sequences, orientation scores, and per-base coverage. Prediction defaults to
batch size 64, at most 512 tokens per sequence, and no automatic mixed precision.

Use an observed BigWig from the same assembly and matching group. The reader
extracts the requested bases and fills missing values with zero. The comparison
returns the matched base count and Pearson correlation after `log1p` of both
signals, following the notebook. The correlation is `None` when undefined.

## Installation

EpiZoo has been tested with the following environment:

| Component | Tested version |
| --- | --- |
| Python | 3.11 |
| PyTorch | 2.7.1 |
| PyTorch CUDA | 12.8 |
| CUDA Toolkit | 12.8.1 |
| FlashAttention | 2.8.3 |
| GPU | NVIDIA RTX 4090 |

We recommend using a Conda environment to ensure reproducibility.

### 1. Clone EpiZoo

``` bash
git clone https://github.com/likeyi19/EpiZoo.git
cd EpiZoo
```

### 2. Create the Conda environment

``` bash
conda env create -f environment.yml
conda activate epizoo
```

The environment includes Python 3.11 and CUDA Toolkit 12.8.1.

### 3. Install PyTorch

Install the tested PyTorch build with CUDA 12.8 support:

``` bash
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu128
```

### 4. Install FlashAttention

EpiZoo uses FlashAttention for efficient Transformer computation.

The tested version is FlashAttention 2.8.3.

``` bash
MAX_JOBS=4 pip install flash-attn==2.8.3 --no-build-isolation
```

### 5. Install EpiZoo dependencies

For the core EpiZoo model and cell embedding inference:

``` bash
pip install -e .
```

For the full set of optional dependencies used by tutorials, visualization, sequence analysis, interpretation and fine-tuning:

``` bash
pip install -e ".[full]"
```

## Tutorials

  Tutorial                     Description
  ---------------------------- ---------------------------------
  01_extract_cell_embeddings   Extract EpiZoo cell embeddings
  02_finetune_epizoo           Fine-tune EpiZoo
  03_posttrain_new_species     Adapt EpiZoo to new species
  04_annotation                Cell type annotation
  05_data_imputation           Accessibility imputation
  06_cancer                    Mutation prioritization
  07_sequence_prediction       Sequence-to-function prediction

## Citation

If you use EpiZoo in your research, please cite:

``` text
Li K, Chen X et al.
EpiZoo: a DNA sequence-aware foundation model for cross-species single-cell epigenomics.
```

## Model checkpoint

The pretrained EpiZoo checkpoint can be downloaded at [pretrained_EpiZoo.pth](https://drive.google.com/file/d/1Xs5R_LAMbB_Zqpg7SFHlrAMfVcdcGwVE/view?usp=drive_link))

## License

MIT License

This project is released under the MIT License.

### Sequence attribution and candidate windows

`epizoo.inference.seq.run_seq_attribution` computes signed Captum Integrated
Gradients on the DNABERT2 input embeddings. It holds one trained cell-group
embedding fixed and uses a zero embedding baseline. The returned scores sum
embedding-dimension contributions, project by tokenizer offsets and apply
Gaussian smoothing. The optional crop slices the full DNA and attribution
after integration. The defaults are 50 steps, a 512-token context and a smoothing
sigma of 1. Use `internal_batch_size` to bound the interpolation batch size.

The method follows the Figure 6g–h attribution code in the original research
notebook `20260529_code/CREsted/enhancer_prediction.ipynb` and the public
`examples/07_predict_peak.ipynb` demonstration. Actual DNABERT2 offsets correct
the cursor shift after unknown tokens. Encoded coverage includes unknown-token
spans. Informative coverage excludes these spans, which receive no raw
nucleotide contribution. The full-length score array retains the original
Gaussian smoothing before cropping. Smoothed values outside informative
coverage do not supply nucleotide evidence or motif peaks.

`extract_top_motifs_for_meme` retains the original signed peak selection and
opposite-sign masking. Set `structured=True` for exact ordered candidate
coordinates and scores, or omit it for the original FASTA output. An optional
`eligible` mask limits peaks to informative bases and masks other positions
inside the reported window.
`epizoo.visualization.plot_attribution_logo` accepts existing Matplotlib axes
for aligned or annotated composition.


### DNA variant effects

`epizoo.data.variants.prepare_variants` binds genomic SNVs or exact sequence pairs
to the ordered decoder vocabulary. Genomic `pos` is 1-based. Inline `start` and
`end` can express one zero-based half-open base instead. For genomic inputs,
install the sequence extra and bedtools and supply an indexed FASTA.
`read_variants` reads VCF or headered CHROM/POS/REF/ALT CSV and TSV. All applicable
overlaps and unscored records retain their input ordinals.

`epizoo.inference.score_mutations_loa` takes a native model, SEAM model, ordered
reference cell DataLoader and prepared sequence pairs with decoder-local
`mut_idx`. It reuses the reference cell embeddings and decoder predictions for
the current batch. The default output keeps compact per-cell point, window
and global metrics. Each supplied population independently selects its sensitive
cells from the complete ordered metrics for its cell indices. Use
`return_predictions=True` for the full prediction matrices. The native magnitude,
signed mean local log₂ fold change, directional LoA and sensitive indices are
returned together. Use `return_encoding=True` for observed SEAM alteration
coverage, truncation, unknown-token coverage and exact REF/ALT input equality.
The default single-mutation return format remains available.
