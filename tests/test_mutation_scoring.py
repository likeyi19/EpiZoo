import numpy as np
import torch
from torch import nn

from epizoo.data.variants import prepare_variants, read_variants
from epizoo.inference import mutations


def test_genomic_binding_keeps_overlaps_and_unscored(tmp_path):
    fasta = tmp_path/'ref.fa'
    fasta.write_text('>chr1\nACGTACGTACGT\n')
    vcf = tmp_path/'opaque-upload.attachment'
    vcf.write_text('##fileformat=VCFv4.2\n##contig=<ID=chr1,length=12>\n'
                   '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n'
                   'chr1\t4\tobserved\tT\tA,C\t.\tPASS\t.\n'
                   'chr1\t9\toutside\tA\tC\t.\tPASS\t.\n'
                   'chr1\t4\twrong\tG\tC\t.\tPASS\t.\n')
    rows = read_variants(vcf)
    result = prepare_variants(rows, ['chr1:2-5', 'chr1:0-4', 'chr1:5-8'], fasta)
    matches = result['scored_candidates']
    assert [(r['input_index'], r['mut_idx'], r['ref_sequence'], r['alt_sequence'])
            for r in matches] == [(0, 0, 'GTA', 'GAA'), (0, 1, 'ACGT', 'ACGA'),
                                  (1, 0, 'GTA', 'GCA'), (1, 1, 'ACGT', 'ACGC')]
    assert [(r['id'], r['reason']) for r in result['unscored']] == [
        ('outside', 'no_effective_ccre_overlap'), ('wrong', 'reference_allele_mismatch')]


class DecoderModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.signal_decoder = nn.Linear(2, 4, bias=False)
        self.signal_decoder.weight.data.copy_(torch.tensor([[1, .1], [-1, .1], [3, 1], [2, 1]]))
        self.cell_forwards = 0

    def forward(self, input_ids, return_transformer_out, cancer_type_ids=None):
        self.cell_forwards += 1
        emb = input_ids.float()
        if cancer_type_ids is not None:
            emb = emb + cancer_type_ids[:, None]
        return {'cell_emb': emb}


def test_batch_matches_single_and_reuses_reference(monkeypatch):
    monkeypatch.setattr(mutations, 'compute_seq_delta_embedding',
                        lambda *args, **kwargs: torch.tensor([.2, .03]))
    model = DecoderModel()
    calls = []
    model.signal_decoder.register_forward_hook(lambda *args: calls.append(1))
    loader = [torch.tensor([[1, 2], [0, 2]]), (torch.tensor([[1, 0], [-1, 0]]), ['mouse']*2,
                                               torch.tensor([0, 1]))]
    inputs = [dict(ref_sequence='A', alt_sequence='T', mut_idx=idx) for idx in (0, 1)]
    direct = [mutations.score_mutation_loa(model, None, loader, **row, cfg_path='unused',
                                         device='cpu', top_k=2, show_progress=False,
                                         return_predictions=True) for row in inputs]
    model.cell_forwards = 0
    calls.clear()
    batch = mutations.score_mutations_loa(model, None, loader, inputs, 'unused', device='cpu',
        top_k=2, show_progress=False, return_predictions=True, populations={'one': [2], 'other': [0, 1, 3]})
    assert model.cell_forwards == 2
    assert len(calls) == 6
    for expected, actual in zip(direct, batch):
        assert expected['score'] == actual['score']
        for key in ('ref_pred', 'alt_pred', 'loa', 'delta_embedding'):
            np.testing.assert_array_equal(expected[key], actual[key])
        for key in ('point', 'global', 'window'):
            np.testing.assert_array_equal(expected['metrics'][key], actual['metrics'][key])
        assert actual['populations']['one']['sensitive_indices'].tolist() == [2]
        assert len(actual['populations']['other']['sensitive_indices']) == 2
    assert batch[0]['direction'] == 'increase'
    assert batch[1]['direction'] == 'decrease'
    assert batch[0]['directional_loa'] < 0 < batch[1]['directional_loa']


def test_sensitive_selection_spans_all_batches(monkeypatch):
    from epizoo.metrics.loa import summarize_mutation_effect

    monkeypatch.setattr(mutations, 'compute_seq_delta_embedding',
                        lambda *args, **kwargs: torch.tensor([.2, .03]))
    model = DecoderModel()
    values = torch.arange(-2, 2, 4/223)
    loader = list(torch.stack((values, torch.zeros_like(values)), dim=1).split(19))
    mutation = dict(ref_sequence='A', alt_sequence='T', mut_idx=1)
    score, = mutations.score_mutations_loa(model, None, loader, [mutation], 'unused',
        device='cpu', show_progress=False, populations={'small': [1, 3, 212]})
    summary = summarize_mutation_effect(score['metrics'])
    assert len(score['sensitive_indices']) == 200
    assert max(score['sensitive_indices']) >= 209
    np.testing.assert_array_equal(score['sensitive_indices'], summary['sensitive_indices'])
    assert score['score'] == summary['score']
    assert set(score['populations']['small']['sensitive_indices']) == {1, 3, 212}
    assert 'ref_pred' not in score


def test_mutation_encoding_uses_native_ids_and_masks():
    from pathlib import Path

    class TokenModel(nn.Module):
        def forward(self, input_ids, attention_mask):
            return (input_ids.float() * attention_mask).sum(dim=1, keepdim=True)

    config = str(Path(__file__).resolve().parents[1]/"config/SEAM_config")
    cases = [
        ("ACGTACGT", "ACGTCCGT", 32, ("represented", "represented"), False),
        ("ACGT"*25, "ACGT"*24+"CCGT", 5, ("truncated", "truncated"), True),
        ("ACGTNACGT", "ACGTAACGT", 32, ("unknown_token", "represented"), False),
        ("ACGTN", "ACGTX", 32, ("unknown_token", "unknown_token"), True),
        ("AAAA", "AAAAA", 32, ("ambiguous_correspondence", "ambiguous_correspondence"), False),
    ]
    for reference, alternative, limit, expected, identical in cases:
        arguments = (TokenModel(), reference, alternative, config)
        delta = mutations.compute_seq_delta_embedding(*arguments, device="cpu", max_length=limit)
        audited, evidence = mutations.compute_seq_delta_embedding(
            *arguments, device="cpu", max_length=limit, return_encoding=True,
        )
        np.testing.assert_array_equal(audited.numpy(), delta.numpy())
        assert evidence["effective_inputs_identical"] is identical
        assert tuple(evidence[allele]["alteration_status"] for allele in ("reference", "alternative")) == expected
        if identical:
            assert not np.any(audited.numpy())


def test_native_aliases_and_reference_metadata_preserve_input(tmp_path):
    from epizoo.data.variants import variant_reference_metadata

    fasta = tmp_path/'ref.fa'
    fasta.write_text('>chr1\nACGTACGTACGT\n')
    vcf = tmp_path/'caller-input'
    vcf.write_text('##fileformat=VCFv4.2\n##reference=mm10\n'
                   '##contig=<ID=1,length=12,assembly=mm10>\n'
                   '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n'
                   '1\t4\talias\tT\tA,G\t.\tPASS\t.\n')
    assert variant_reference_metadata(vcf) == (('reference','mm10'), ('contig.assembly','mm10'))
    matches = prepare_variants(read_variants(vcf), ['Chr1:1-5', 'chr1:2-6'], fasta)['scored_candidates']
    assert len(matches) == 4
    assert [(m['source_record'],m['allele_index'],m['mut_idx']) for m in matches] == [
        (1,1,0),(1,1,1),(1,2,0),(1,2,1)]
    assert all(m['chrom']=='1' and m['resolved_chrom']=='chr1' for m in matches)
    assert {m['reference_ccre'] for m in matches} == {'chr1:1-5','chr1:2-6'}
    unnamed = tmp_path/'ambiguous.fa'
    unnamed.write_text('>chr1\nACGT\n>Chr1\nACGT\n')
    ambiguous = prepare_variants(read_variants(vcf), ['chr1:0-4'], unnamed)
    assert not ambiguous['scored_candidates']
    assert {m['reason'] for m in ambiguous['unscored']} == {'ambiguous_reference_contig'}
