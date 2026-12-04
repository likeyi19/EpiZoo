# epizoo/inference/mutations.py

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Union

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader

from epizoo.data import SEAMDataset, collate_fn_seam
from epizoo.inference.embeddings import extract_seq_embeddings
from epizoo.inference.signals import (
    _decode_prediction,
    _prepare_delta_emb,
    _reference_signal_batches,
    predict_signal_delta,
)
from epizoo.inference.utils import get_device
from epizoo.metrics.loa import (
    compute_mutation_metrics,
    summarize_loa_score,
    summarize_mutation_effect,
)


ArrayLike = Union[np.ndarray, torch.Tensor]


@torch.no_grad()
def compute_seq_delta_embedding(
    seam_model,
    ref_sequence: str,
    alt_sequence: str,
    cfg_path: str,
    device: Optional[str] = None,
    max_length: int = 512,
    batch_size: int = 2,
    num_workers: int = 0,
    use_amp: bool = True,
    return_encoding: bool = False,
    mutation_offset: Optional[int] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, dict]]:
    """
    Compute sequence-level mutation embedding.

    delta_embedding = SEAM(alt_sequence) - SEAM(ref_sequence)

    Parameters
    ----------
    seam_model:
        SEAM model.

    ref_sequence:
        Reference DNA sequence.

    alt_sequence:
        Mutated DNA sequence.

    cfg_path:
        Configuration file path for the SEAM model.

    Returns
    -------
    delta_embedding:
        Tensor with shape [emb_dim].
    """

    dataset = SEAMDataset(
        sequences=[ref_sequence, alt_sequence],
        cfg_path=cfg_path,
        max_length=max_length,
        return_index=True,
    )

    inputs = dataset
    if return_encoding:
        # These same encoded IDs and masks enter SEAM through the usual collator.
        from epizoo.inference.mutation_encoding import encoding_evidence

        encoded = [dataset.encode(i, offsets=dataset.tokenizer.is_fast) for i in range(len(dataset))]
        inputs = [dataset._item(i, item) for i, item in enumerate(encoded)]
        evidence = encoding_evidence(dataset.sequences, encoded, dataset.tokenizer, max_length, mutation_offset)

    dataloader = DataLoader(
        inputs,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn_seam,
    )

    seq_emb = extract_seq_embeddings(
        model=seam_model,
        dataloader=dataloader,
        device=device,
        use_amp=use_amp,
        return_numpy=False,
        show_progress=False,
    )

    ref_emb = seq_emb[0]
    alt_emb = seq_emb[1]

    delta = alt_emb - ref_emb
    return (delta, evidence) if return_encoding else delta


@torch.no_grad()
def predict_mutation_signals(
    model,
    dataloader,
    delta_embedding: ArrayLike,
    device: Optional[str] = None,
    use_amp: bool = True,
    apply_sigmoid: bool = True,
    return_numpy: bool = False,
    show_progress: bool = True,
):
    """
    Predict reference and mutation-perturbed signals.

    This is a mutation-specific wrapper around `predict_signal_delta`.

    For each cell:
        ref_pred = decoder(cell_emb)
        alt_pred = decoder(cell_emb + delta_embedding)
        loa = alt_pred - ref_pred

    Parameters
    ----------
    model:
        EpiZooCancer or compatible EpiZoo model.

    dataloader:
        Dataloader from InferenceCellDatasetCancer + inference_collate_fn_cancer,
        or any dataloader supported by predict_signal_delta.

    delta_embedding:
        Mutation embedding with shape [emb_dim] or [1, emb_dim].

    apply_sigmoid:
        Whether to apply sigmoid to decoder logits.
        For BCEWithLogits-trained signal decoders, this should usually be True.

    Returns
    -------
    outputs:
        {
            "ref_pred": Tensor or ndarray [num_cells, num_ccres],
            "alt_pred": Tensor or ndarray [num_cells, num_ccres],
            "loa":      Tensor or ndarray [num_cells, num_ccres],
        }
    """

    return predict_signal_delta(
        model=model,
        dataloader=dataloader,
        delta_emb=delta_embedding,
        device=device,
        use_amp=use_amp,
        apply_sigmoid=apply_sigmoid,
        return_numpy=return_numpy,
        show_progress=show_progress,
    )


@torch.no_grad()
def score_mutation_loa(
    model,
    seam_model,
    dataloader,
    ref_sequence: str,
    alt_sequence: str,
    mut_idx: int,
    cfg_path: str,
    device: Optional[str] = None,
    max_length: int = 512,
    window_size: int = 10,
    top_k: int = 200,
    eps: float = 1e-6,
    use_amp: bool = True,
    return_predictions: bool = False,
    show_progress: bool = True,
    return_encoding: bool = False,
    mutation_offset: Optional[int] = None,
) -> Dict[str, object]:
    """
    End-to-end LoA scoring for one mutation.

    Steps:
        1. Compute delta_embedding = SEAM(alt) - SEAM(ref)
        2. Predict ref_pred and alt_pred for all cells
        3. Compute per-cell point / window / global mutation metrics
        4. Final LoA score =
           abs(mean(point score of top-k cells ranked by global score))

    Parameters
    ----------
    mut_idx:
        The mutation cCRE index in decoder signal space.
        This should be 0-based and should NOT include CCRE_TOKEN_OFFSET.

    Returns
    -------
    result:
        {
            "score": float,
            "metrics": {
                "point": ndarray [num_cells],
                "window": ndarray [num_cells],
                "global": ndarray [num_cells],
            },
            "delta_embedding": ndarray [emb_dim],
            optionally:
                "ref_pred", "alt_pred", "loa"
        }
    """

    device = get_device(device)

    delta_embedding = compute_seq_delta_embedding(
        seam_model=seam_model,
        ref_sequence=ref_sequence,
        alt_sequence=alt_sequence,
        cfg_path=cfg_path,
        device=device,
        max_length=max_length,
        use_amp=use_amp,
        **({"return_encoding": True, "mutation_offset": mutation_offset} if return_encoding else {}),
    )
    if return_encoding:
        delta_embedding, encoding = delta_embedding

    pred = predict_mutation_signals(
        model=model,
        dataloader=dataloader,
        delta_embedding=delta_embedding,
        device=device,
        use_amp=use_amp,
        apply_sigmoid=True,
        return_numpy=False,
        show_progress=show_progress,
    )

    metrics = compute_mutation_metrics(
        ref_pred=pred["ref_pred"].to(device),
        alt_pred=pred["alt_pred"].to(device),
        mut_idx=mut_idx,
        window_size=window_size,
        eps=eps,
        return_numpy=False,
    )

    score = summarize_loa_score(
        mutation_metrics=metrics,
        top_k=top_k,
    )

    result = {
        "score": score,
        "metrics": {
            key: value.detach().cpu().numpy()
            for key, value in metrics.items()
        },
        "delta_embedding": delta_embedding.detach().cpu().numpy(),
    }

    if return_encoding:
        result["encoding_evidence"] = encoding
    if return_predictions:
        result["ref_pred"] = pred["ref_pred"].detach().cpu().numpy()
        result["alt_pred"] = pred["alt_pred"].detach().cpu().numpy()
        result["loa"] = pred["loa"].detach().cpu().numpy()

    return result


@torch.no_grad()
def score_mutations_loa(
    model,
    seam_model,
    dataloader,
    mutations: Sequence[Mapping],
    cfg_path: str,
    device: Optional[str] = None,
    max_length: int = 512,
    window_size: int = 10,
    top_k: int = 200,
    eps: float = 1e-6,
    use_amp: bool = True,
    return_predictions: bool = False,
    show_progress: bool = True,
    populations: Optional[Mapping[str, Sequence[int]]] = None,
    return_encoding: bool = False,
) -> list[dict]:
    """Score ordered sequence pairs and decoder-local indices against one cell stream.

    Each mutation provides ref_sequence, alt_sequence and mut_idx. Metrics and
    optional predictions follow dataloader order. Population indices address
    that order, so use a nonshuffled loader when attaching cell identities.
    Each population independently selects up to top_k sensitive cells.
    """
    if top_k < 1 or window_size < 0 or not np.isfinite(eps) or eps <= 0:
        raise ValueError("Require positive top_k and eps and a nonnegative window_size.")
    if len(mutations) == 0:
        return []
    device = get_device(device)
    model = model.to(device).eval()
    embeddings = {}
    deltas = []
    encodings = []
    for mutation in mutations:
        pair = (mutation["ref_sequence"], mutation["alt_sequence"])
        offset = mutation.get("offset") if return_encoding else None
        key = (*pair, offset)
        if key not in embeddings:
            encoded = compute_seq_delta_embedding(
                seam_model, *pair, cfg_path=cfg_path, device=device,
                max_length=max_length, use_amp=use_amp,
                **({"return_encoding": True, "mutation_offset": offset} if return_encoding else {}),
            )
            delta, evidence = encoded if return_encoding else (encoded, None)
            embeddings[key] = (delta, delta.cpu().numpy(), evidence)
        delta, delta_array, evidence = embeddings[key]
        deltas.append((delta, delta_array))
        encodings.append(evidence)

    prepared = [_prepare_delta_emb(delta, device) for delta, _ in deltas]
    metric_keys = ("point", "window", "global")
    capacity = _cell_count_hint(dataloader)
    metrics = None
    n_cells = 0
    if return_predictions:
        references = []
        alternatives = [[] for _ in mutations]

    for cell_emb, species, ref_pred in _reference_signal_batches(
        model, dataloader, device, use_amp, True, show_progress,
    ):
        stop = n_cells + len(cell_emb)
        if metrics is None or stop > capacity:
            capacity = max(stop, capacity * 2 if metrics is not None else capacity)
            expanded = torch.empty((len(mutations), len(metric_keys), capacity), dtype=torch.float32, device="cpu")
            if metrics is not None:
                expanded[..., :n_cells].copy_(metrics[..., :n_cells])
            metrics = expanded
        if return_predictions:
            references.append(ref_pred.cpu())
        for index, (mutation, delta) in enumerate(zip(mutations, prepared)):
            alt_pred = _decode_prediction(model, cell_emb + delta, species, device, use_amp, True)
            values = compute_mutation_metrics(
                ref_pred, alt_pred, mutation["mut_idx"], window_size, eps, return_numpy=False,
            )
            for metric_index, key in enumerate(metric_keys):
                metrics[index, metric_index, n_cells:stop].copy_(values[key])
            if return_predictions:
                alternatives[index].append(alt_pred.cpu())
        n_cells = stop

    if not n_cells:
        raise ValueError("Mutation scoring requires at least one evaluated cell.")
    groups = {}
    if populations is not None:
        for name, indices in populations.items():
            indices = np.asarray(indices)
            if (indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
                    or indices.min() < 0 or indices.max() >= n_cells
                    or len(np.unique(indices)) != len(indices)):
                raise ValueError(f"Population {name!r} must contain unique valid cell indices.")
            groups[name] = torch.as_tensor(indices, dtype=torch.long, device=device)

    reference = torch.cat(references) if return_predictions else None
    results = []
    for index, (_, delta_array) in enumerate(deltas):
        values = dict(zip(metric_keys, metrics[index, :, :n_cells]))
        summary_values = {key: values[key].to(device) for key in ("point", "global")}
        result = summarize_mutation_effect(summary_values, top_k)
        if groups:
            result["populations"] = {}
            for name, selection in groups.items():
                summary = summarize_mutation_effect(
                    {key: value[selection] for key, value in summary_values.items()}, top_k,
                )
                summary["sensitive_indices"] = selection[summary["sensitive_indices"]].cpu().numpy()
                result["populations"][name] = summary
        result["metrics"] = {key: value.numpy() for key, value in values.items()}
        result["delta_embedding"] = delta_array
        if return_encoding:
            result["encoding_evidence"] = encodings[index]
        if return_predictions:
            alternative = torch.cat(alternatives[index])
            result.update(ref_pred=reference.numpy(), alt_pred=alternative.numpy(),
                          loa=(alternative - reference).numpy())
        results.append(result)
    return results


def _cell_count_hint(dataloader):
    # A regular BatchSampler determines the count including drop_last.
    # Custom and streaming loaders are sized only from rows actually observed.
    sampler = getattr(dataloader, "batch_sampler", None)
    if type(sampler) is BatchSampler:
        try:
            count = len(sampler.sampler)
        except TypeError:
            return 0
        return count // sampler.batch_size * sampler.batch_size if sampler.drop_last else count
    return 0
