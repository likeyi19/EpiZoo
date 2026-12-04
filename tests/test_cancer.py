import numpy as np
import pytest
import torch

from epizoo.data.datasets import (InferenceCellDatasetCancer, encode_cancer_labels,
                                  inference_collate_fn_cancer)
from epizoo.inference.embeddings import extract_cell_embeddings
from epizoo.models.epizoo_cancer import EpiZooCancer, EpiZooCancerConfig


def cancer_model():
    return EpiZooCancer(EpiZooCancerConfig(vocab_size=12, human_vocab_size=4,
        mouse_vocab_size=4, emb_dim=32, num_heads=2, num_layers=0,
        max_rank=8, use_flash_attn=False, num_cancer_types=2))


def test_native_initialization_and_both_dropout_mechanisms():
    model = cancer_model()
    assert 0.5 < model.cancer_emb.weight.std().item() < 1.5
    with torch.no_grad():
        model.cancer_emb.weight.fill_(1.)
    base = torch.zeros(4096, 32)
    ids = torch.zeros(4096, dtype=torch.long)
    torch.manual_seed(23)
    observed = model.train().add_cancer_context(base, ids)
    dropped = (observed == 0).all(dim=1)
    assert 0.08 < dropped.float().mean() < 0.12
    kept = observed[~dropped]
    assert 0.08 < (kept == 0).float().mean() < 0.12
    torch.testing.assert_close(kept[kept != 0], torch.full_like(kept[kept != 0], 1 / 0.9))
    torch.testing.assert_close(model.eval().add_cancer_context(base, ids), torch.ones_like(base))


def test_native_embedding_and_saved_label_ids():
    _, mapping = encode_cancer_labels(['LUAD', 'BRCA', 'LUAD'])
    ids, restored = encode_cancer_labels(['LUAD'], mapping)
    assert ids == [1] and restored == {'BRCA': 0, 'LUAD': 1}
    with pytest.raises(ValueError, match='no learned cancer embedding'):
        encode_cancer_labels(['COAD'], mapping)
    dataset = InferenceCellDatasetCancer([[4], [4]], [0, 0], [0, 1])
    batch = inference_collate_fn_cancer([dataset[0], dataset[1]])
    model = cancer_model().eval()
    embeddings = extract_cell_embeddings(model, [batch], device='cpu', show_progress=False)
    with torch.no_grad():
        expected = model(batch[0], cancer_type_ids=batch[2])['cell_emb'].numpy()
    np.testing.assert_array_equal(embeddings, expected)
    with pytest.raises(ValueError, match='requires a cancer-type ID'):
        extract_cell_embeddings(model, [batch[:2]], device='cpu', show_progress=False)
