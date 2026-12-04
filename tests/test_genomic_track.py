from types import SimpleNamespace

import numpy as np
from pyfaidx import Fasta
from transformers import AutoTokenizer

from epizoo.inference import track


def test_notebook_track_edges_and_half_open_coverage(tmp_path, monkeypatch):
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chr1\nACGTA\n")
    with Fasta(fasta):
        pass

    class Tokenizer:
        def __call__(self, block, **kwargs):
            return {"input_ids": [[0] * len(sequence) for sequence in block]}

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *_a, **_k: Tokenizer())

    def predict(_model, batches, **_settings):
        assert len(list(batches)) == 4
        return {"preds": np.asarray([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.float32)}

    monkeypatch.setattr(track, "predict_seq_accessibility", predict)
    model = SimpleNamespace(cfg=SimpleNamespace(cfg_path="unused", trust_remote_code=False))
    result = track.predict_genomic_track(model, fasta, "chr1", 0, 5, group_indices=[1, 0],
                                          window_size=4, step_size=4, batch_size=1)
    np.testing.assert_array_equal(result["positions"], [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(result["centers"], [0, 4])
    np.testing.assert_array_equal(result["starts"], [-2, 2])
    np.testing.assert_array_equal(result["ends"], [2, 6])
    np.testing.assert_array_equal(result["forward_sequences"], ["NNAC", "GTAN"])
    np.testing.assert_array_equal(result["reverse_sequences"], ["GTNN", "NTAC"])
    np.testing.assert_array_equal(result["averaged_predictions"], [[3, 2], [7, 6]])
    np.testing.assert_array_equal(result["coverage"], [1, 0, 0, 1, 1])
    np.testing.assert_array_equal(result["accessibility"], [[3, 2], [0, 0], [0, 0], [7, 6], [7, 6]])
    assert track.compare_genomic_track(result["accessibility"][:, 0], np.ones(5)) == {"n": 5, "pcc": None}
