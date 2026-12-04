"""Continuous EpiZooSeq inference recovered from the Figure 6e–f notebook."""

import numpy as np
from scipy.stats import pearsonr

from epizoo.inference.seq import predict_seq_accessibility

DEFAULT_WINDOW_SIZE = 2114
DEFAULT_STEP_SIZE = 100

# The original notebook complements A/C/G/T/N and leaves other symbols alone.
_COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def predict_genomic_track(
    model,
    reference,
    chrom: str,
    start: int,
    end: int,
    *,
    group_indices: list[int] | None = None,
    window_size: int = DEFAULT_WINDOW_SIZE,
    step_size: int = DEFAULT_STEP_SIZE,
    coverage_radius: int | None = None,
    batch_size: int = 64,
    max_tokens: int = 512,
    device: str | None = None,
    use_amp: bool = False,
):
    """Predict a basewise track for the zero-based, half-open interval.

    Pass an indexed FASTA path or pair of FASTA and index paths. Each interval
    position is an integer base coordinate. Uncovered bases have signal zero.
    Returns the track, coverage counts, model group indices, window identities
    and DNA, and the separate forward, reverse and averaged predictions.
    """
    from pyfaidx import Fasta
    from transformers import AutoTokenizer

    if not (0 <= start < end and window_size > 0 and step_size > 0
            and batch_size > 0 and max_tokens >= 2):
        raise ValueError("Select an ordered interval and positive native inference settings.")
    if coverage_radius is None:
        coverage_radius = window_size // 4
    if coverage_radius < 0:
        raise ValueError("The coverage radius must be nonnegative.")

    fasta_path, index_path = reference if isinstance(reference, (tuple, list)) else (reference, None)
    tokenizer = AutoTokenizer.from_pretrained(model.cfg.cfg_path, trust_remote_code=model.cfg.trust_remote_code)
    centers = np.arange(start, end, step_size)
    starts = centers - window_size // 2
    ends = starts + window_size
    forward, reverse, token_counts = [], [], []
    with Fasta(fasta_path, indexname=index_path, build_index=False, rebuild=False) as fasta:
        if chrom not in fasta or end > len(fasta[chrom]):
            raise ValueError("The query interval must be within the reference contig.")
        for left, right in zip(starts, ends):
            sequence = str(fasta[chrom][max(0, int(left)):int(right)].seq).upper()
            if len(sequence) < window_size:
                pad_left = max(0, -int(left))
                pad_right = window_size - len(sequence) - pad_left
                sequence = "N" * pad_left + sequence + "N" * pad_right
            forward.append(sequence)
            reverse.append(sequence.translate(_COMPLEMENT)[::-1])

    def batches():
        for offset in range(0, len(centers), batch_size):
            for sequences in (forward, reverse):
                block = sequences[offset:offset + batch_size]
                untruncated = tokenizer(block, truncation=False, padding=False, verbose=False)
                token_counts.append([len(row) for row in untruncated['input_ids']])
                yield tokenizer(block, return_tensors='pt', padding=True, truncation=True, max_length=max_tokens)

    raw = predict_seq_accessibility(model, batches(), device=device, use_amp=use_amp, show_progress=False)['preds']
    groups = list(range(raw.shape[1])) if group_indices is None else list(group_indices)
    if not groups or len(set(groups)) != len(groups) or any(not 0 <= i < raw.shape[1] for i in groups):
        raise ValueError("Select unique group indices from the model's fixed axis.")
    oriented = [[], []]
    for offset in range(0, len(centers), batch_size):
        size = min(batch_size, len(centers) - offset)
        for strand, position in enumerate((2 * offset, 2 * offset + size)):
            oriented[strand].append(raw[position:position + size, groups])
    fwd, rc = (np.concatenate(parts) for parts in oriented)
    averaged = (fwd + rc) / 2.0

    # These ordered slice additions and their half-open endpoints are from
    # predict_genomic_track, cell 0 of the Figure 6e–f research notebook.
    counts = np.zeros(end - start)
    sums = np.zeros((end - start, len(groups)))
    for center, values in zip(centers, averaged):
        rel_s = max(0, center - start - coverage_radius)
        rel_e = min(end - start, center - start + coverage_radius)
        if rel_s >= end - start or rel_e <= 0:
            continue
        sums[rel_s:rel_e] += values
        counts[rel_s:rel_e] += 1
    values = np.divide(sums, counts[:, None], out=np.zeros_like(sums), where=counts[:, None] != 0)
    return dict(chrom=chrom, positions=np.arange(start, end), coverage=counts.astype(np.int64), accessibility=values,
                group_indices=groups, centers=centers, starts=starts, ends=ends,
                forward_sequences=np.asarray(forward), reverse_sequences=np.asarray(reverse),
                forward_predictions=fwd, reverse_predictions=rc, averaged_predictions=averaged,
                forward_token_counts=np.asarray([n for block in token_counts[::2] for n in block]),
                reverse_token_counts=np.asarray([n for block in token_counts[1::2] for n in block]),
                window_size=window_size, step_size=step_size, coverage_radius=coverage_radius,
                batch_size=batch_size, max_tokens=max_tokens, use_amp=use_amp)


def compare_genomic_track(predicted, observed):
    """Pearson on matched position signals after the notebook's log1p transform."""
    predicted = np.asarray(predicted)
    observed = np.asarray(observed)
    if predicted.ndim != 1 or predicted.shape != observed.shape:
        raise ValueError("Observed and predicted signals must share the matched position axis.")
    if not (np.isfinite(predicted).all() and np.isfinite(observed).all()
            and (predicted >= 0).all() and (observed >= 0).all()):
        raise ValueError("Track comparison requires finite nonnegative matched signals.")
    x, y = np.log1p(predicted), np.log1p(observed)
    pcc = None if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0 else float(pearsonr(x, y).statistic)
    return dict(n=len(x), pcc=pcc)


def read_genomic_bigwig(path, chrom, start, end):
    """Read the notebook's exact observed bases, replacing missing signal with zero."""
    import pyBigWig

    with pyBigWig.open(str(path)) as track:
        if not track.isBigWig() or not 0 <= start < end <= (track.chroms(chrom) or 0):
            raise ValueError("Select a BigWig covering the requested reference coordinate range.")
        values = np.array(track.values(chrom, start, end))
    if values.size == 0:
        values = np.full(end - start, np.nan)
    return np.nan_to_num(values)
