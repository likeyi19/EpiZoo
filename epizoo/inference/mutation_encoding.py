"""Coverage of sequence changes in the actual SEAM inputs."""

from itertools import groupby, takewhile

import numpy as np
import torch

from .seq import _project_token_offsets


def mutation_spans(reference, alternative, offset=None):
    """Describe altered intervals without assigning an ambiguous indel position."""
    if offset is not None:
        if type(offset) is not int or not 0 <= offset < min(len(reference), len(alternative)):
            return "invalid_supplied_offset", (None, None)
        return "genomic_snv", ([(offset, offset + 1)], [(offset, offset + 1)])
    if len(reference) == len(alternative):
        spans = []
        for differs, positions in groupby(range(len(reference)), lambda i: reference[i] != alternative[i]):
            if differs:
                start = end = next(positions)
                for end in positions:
                    pass
                spans.append((start, end + 1))
        return "shared_sequence_offsets", (spans, spans)

    def common_run(pairs):
        return sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], pairs))

    prefix = common_run(zip(reference, alternative))
    suffix = common_run(zip(reversed(reference), reversed(alternative)))
    if prefix + suffix > min(len(reference), len(alternative)):
        return "ambiguous_indel_correspondence", (None, None)
    # Report the changed segments bounded by shared ends. There is no mapping
    # between individual bases inside a variable-length segment.
    return "shared_flanks", ([(prefix, len(reference) - suffix)],
                             [(prefix, len(alternative) - suffix)])


def _coverage(sequence, tokens, spans, unknown_id):
    active = tokens["attention_mask"][0].bool()
    evidence = {"effective_tokens": int(active.sum()), "sequence_bases": len(sequence)}
    if "offset_mapping" not in tokens:
        return dict(evidence, alteration_status="offsets_unavailable")
    present = (active & ~tokens["special_tokens_mask"][0].bool()).numpy()
    ids = tokens["input_ids"][0].tolist()
    try:
        _, covered, unknown = _project_token_offsets(
            tokens["offset_mapping"][0].tolist(), np.zeros(len(ids)), present,
            ids, unknown_id, len(sequence),
        )
    except ValueError:
        return dict(evidence, alteration_status="offsets_unavailable",
                    coverage_issue="invalid_or_overlapping_offsets")
    omitted_by_truncation = np.zeros(len(sequence), dtype=bool)
    overflow = tokens.encodings[0].overflowing
    for part in overflow:
        for (start, end), special in zip(part.offsets, part.special_tokens_mask):
            if not special:
                omitted_by_truncation[start:end] = True
    omitted_by_truncation &= ~covered
    evidence.update(covered_bases=int(covered.sum()), unknown_bases=int(unknown.sum()),
                    truncated_bases=int(omitted_by_truncation.sum()))
    if spans is None:
        return dict(evidence, alteration_status="ambiguous_correspondence")
    target = np.zeros(len(sequence), dtype=bool)
    for start, end in spans:
        # A gap uses its available flanking bases to describe breakpoint visibility.
        if start == end:
            start, end = max(0, start - 1), min(len(sequence), end + 1)
        target[start:end] = True
    known = int((target & covered & ~unknown).sum())
    unknown_count = int((target & unknown).sum())
    truncated_count = int((target & omitted_by_truncation).sum())
    total = int(target.sum())
    if not total:
        status = "no_altered_bases"
    elif known == total:
        status = "represented"
    elif unknown_count == total:
        status = "unknown_token"
    elif truncated_count == total:
        status = "truncated"
    elif known or unknown_count or truncated_count:
        status = "incomplete_coverage"
    else:
        status = "uncovered"
    return dict(evidence, altered_spans=[list(span) for span in spans],
                alteration_status=status, target_bases=total, informative_target_bases=known,
                unknown_target_bases=unknown_count, truncated_target_bases=truncated_count)


def encoding_evidence(sequences, encodings, tokenizer, max_length, offset):
    mode, spans = mutation_spans(*sequences, offset)
    ref, alt = encodings
    return {
        "max_length": max_length,
        "padding_before_collation": False,
        "truncation_enabled": True,
        "truncation_side": tokenizer.truncation_side,
        "correspondence": mode,
        "effective_inputs_identical": all(torch.equal(ref[key], alt[key])
                                          for key in ("input_ids", "attention_mask")),
        "reference": _coverage(sequences[0], ref, spans[0], tokenizer.unk_token_id),
        "alternative": _coverage(sequences[1], alt, spans[1], tokenizer.unk_token_id),
    }
