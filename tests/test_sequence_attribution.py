from pathlib import Path

import numpy as np
import pytest

from epizoo.inference.seq import (
    _project_token_offsets,
    extract_top_motifs_for_meme,
    token_scores_to_base_scores,
)


def test_projection_matches_original_for_unambiguous_dna_and_excludes_truncation():
    scores = np.array([100, 2, -3, 100], dtype=np.float32)
    offsets = [(0, 0), (0, 3), (3, 5), (0, 0)]
    values, represented, unknown = _project_token_offsets(offsets, scores,
        [False, True, True, False], [1, 11, 12, 2], 0, 7)
    np.testing.assert_array_equal(values, token_scores_to_base_scores(
        ['[CLS]', 'ACT', 'GG', '[SEP]'], scores, 'ACTGGTA'))
    assert represented.tolist() == [True] * 5 + [False] * 2
    assert not unknown.any()


def test_bundled_tokenizer_unknown_span_preserves_later_positions():
    from transformers import AutoTokenizer

    config = Path(__file__).resolve().parents[1] / 'config' / 'SEAM_config'
    tokenizer = AutoTokenizer.from_pretrained(str(config), trust_remote_code=True)
    dna = 'ACGTNACGT'
    encoded = tokenizer(dna, return_offsets_mapping=True, return_special_tokens_mask=True)
    offsets, ids = encoded['offset_mapping'], encoded['input_ids']
    active = [not special for special in encoded['special_tokens_mask']]
    values, represented, unknown = _project_token_offsets(offsets, np.arange(len(ids)), active,
                                                          ids, tokenizer.unk_token_id, len(dna))
    assert np.flatnonzero(unknown).tolist() == [4]
    assert represented.all()
    assert values[4] == 0
    assert values[5] == next(i for i, (start, end) in enumerate(offsets) if start <= 5 < end)
    baseline = token_scores_to_base_scores(tokenizer.convert_ids_to_tokens(ids),
                                           np.arange(len(ids)), dna)
    assert not np.array_equal(values, baseline)


@pytest.mark.parametrize('mode,sign', [('activator', 1), ('repressor', -1)])
def test_unknown_and_truncated_bases_never_seed_candidates(mode, sign):
    from epizoo.inference.seq import smooth_attribution_scores

    scores, encoded, unknown = _project_token_offsets(
        [(0, 0), (0, 1), (1, 3), (3, 4), (0, 0)],
        sign * np.array([2e3, 0, 1e3, 5, 2e3]),
        [False, True, True, True, False], [1, 3, 0, 4, 2], 0, 6)
    np.testing.assert_array_equal(scores, [0, 0, 0, sign * 5, 0, 0])
    assert encoded.tolist() == [True, True, True, True, False, False]
    assert unknown.tolist() == [False, True, True, False, False, False]
    smoothed = smooth_attribution_scores(scores)
    assert smoothed[2] != 0 and smoothed[4] != 0
    rows = extract_top_motifs_for_meme('ANNTGC', smoothed, window_size=5, mode=mode,
                                       structured=True, eligible=encoded & ~unknown)
    assert [(row['peak_index'], row['sequence'], row['query']) for row in rows] == [
        (3, 'NNTGC', 'NNTNN'), (0, 'ANN', 'ANN')]


@pytest.mark.parametrize('mode', ['activator', 'repressor'])
def test_structured_candidates_retain_fasta_order_masks_edges_and_scores(mode):
    dna = 'ACGTTTGAA'
    scores = np.array([9, -2, 4, -5, 0, -1, 2, 8, -6], dtype=np.float32) * (
        1 if mode == 'activator' else -1)
    rows = extract_top_motifs_for_meme(dna, scores, top_k=2, window_size=4, mode=mode, structured=True)
    assert [(row['peak_index'], row['start'], row['end'], row['sequence'], row['query'])
            for row in rows] == [(0, 0, 3, 'ACG', 'ANG'), (7, 5, 9, 'TGAA', 'NGAN')]
    fasta = extract_top_motifs_for_meme(dna, scores, top_k=2, window_size=4, mode=mode)
    assert fasta.splitlines()[1::2] == [row['query'] for row in rows]
    assert all(row['score'] == scores[row['peak_index']] for row in rows)
    assert extract_top_motifs_for_meme(dna, scores, structured=True, mode=mode,
                                      eligible=[False] * len(dna)) == []
    assert extract_top_motifs_for_meme('', [], structured=True) == []
