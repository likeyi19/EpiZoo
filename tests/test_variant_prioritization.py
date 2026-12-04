import gzip
import shutil

import pytest

from epizoo.data.variants import prepare_variants, read_variants, variant_reference_metadata
from epizoo.inference.variant_prioritization import (
    driver_gene_enrichment, nearest_genes, read_cgc_tier1, select_high_impact,
)


@pytest.mark.skipif(not shutil.which("bedtools"), reason="native bedtools required")
def test_maf_observation_classification_and_edit_lineage(tmp_path):
    pytest.importorskip("pyfaidx")
    path = tmp_path/"opaque"
    with gzip.open(path, "wt") as out:
        out.write("#version 2.4\nChromosome\tStart_Position\tEnd_Position\tReference_Allele\t"
                  "Tumor_Seq_Allele2\tNCBI_Build\tTumor_Sample_Barcode\tProject_ID\tVariant_Classification\n"
                  "1\t3\t3\tG\tT\tGRCh38\tS1\tTCGA-X\tIntron\n"
                  "chr1\t3\t3\tG\tT\tGRCh38\tS2\tTCGA-X\tIntron\n"
                  "1\t3\t3\tG\tT\tGRCh38\tS3\tTCGA-Y\tIntron\n"
                  "1\t3\t3\tG\tT\tGRCh38\tS3\tTCGA-Y\tMissense_Mutation\n"
                  "1\t4\t5\tTA\t-\tGRCh38\tS1\tTCGA-X\tIntron\n"
                  "1\t4\t5\t-\tGG\tGRCh38\tS1\tTCGA-X\tIntron\n"
                  "1\t3\t3\tC\tA\tGRCh38\tS1\tTCGA-X\tIntron\n")
    variants = read_variants(path)
    assert variant_reference_metadata(path) == (("maf.ncbi_build", "GRCh38"),)
    assert [row["sample"] for row in variants[:3]] == ["S1", "S2", "S3"]
    assert variants[1]["chrom"] == "chr1"
    fasta = tmp_path/"reference.fa"
    fasta.write_text(">chr1\nACGTACGT\n")
    vocabulary = ["chr1:0-8", "chr1:1-7"]
    plain = prepare_variants(variants, vocabulary, fasta)
    assert len(plain["scored_candidates"]) == 12
    assert plain["scored_candidates"][8]["alt_sequence"] == "ACGCGT"
    assert plain["scored_candidates"][10]["alt_sequence"] == "ACGTGGACGT"
    assert "offset" not in plain["scored_candidates"][8]
    paper = prepare_variants(variants, vocabulary, fasta, maf_deduplication=True)
    assert len(paper["scored_candidates"]) == 8
    assert paper["scored_candidates"][0]["duplicate_source_records"] == [2]
    assert [row["reason"] for row in paper["unscored"]] == [
        "duplicate_research_maf_observation", "outside_research_noncoding_maf_classes",
        "reference_allele_mismatch",
    ]


def test_quantile_and_mutation_fisher():
    assert select_high_impact([-4, -3, -2, -2]) == dict(threshold=-2.0, high_impact=[False, False, True, True])
    assert select_high_impact([1, 2, 3, 4], .25)["threshold"] == 3.25
    from scipy.stats import fisher_exact

    expected = fisher_exact([[2, 1], [1, 2]])
    observed = driver_gene_enrichment([1, 1, 1, 0, 0, 0], ["A", "A", None, "A", None, "B"], ["A"])
    assert observed == dict(a=2, b=1, c=1, d=2, odds_ratio=expected.statistic, p_value=expected.pvalue)
    assert driver_gene_enrichment([1], [None], ["A"])["p_value"] == 1


def test_native_nearest_winner_overlap_ties_and_unmapped(tmp_path):
    pytest.importorskip("pyranges")
    path = tmp_path/"opaque"
    with gzip.open(path, "wt") as out:
        for start, end, name, biotype in [(1, 4, "A", "protein_coding"), (5, 9, "B", "lncRNA"),
                                         (5, 7, "C", "protein_coding"), (4, 5, "D", "miRNA")]:
            out.write(f'chr1\tsource\tgene\t{start}\t{end}\t.\t+\t.\t'
                      f'gene_id "id{name}"; gene_type "{biotype}"; gene_name "{name}";\n')
    result = nearest_genes([["chr1", 4, 5], ["chr1", 5, 6], ["chr2", 5, 6]], path)
    assert [row["gene_name"] for row in result] == ["A", "B", None]
    assert [row["distance"] for row in result] == [1, 0, None]
    assert [{g["gene_name"] for g in row["ties"]} for row in result] == [{"A", "B", "C"}, {"B", "C"}, set()]
    assert nearest_genes([["chr1", 4, 5]], path, historical_gtf_start=False)[0]["gene_name"] == "B"


def test_cosmic_uses_only_tier_one_and_preserves_original_symbol(tmp_path):
    path = tmp_path/"census.tsv"
    path.write_text("Gene Symbol\tTier\tCOSMIC_GENE_ID\nLegacy\t1\tCOSG1\nB\t2\tCOSG2\n")
    assert read_cgc_tier1(path, symbol_aliases={"Legacy": "Modern"}) == [
        dict(source_symbol="Legacy", source_gene_id="COSG1", gene_name="Modern", tier=1)]


def test_candidate_statistics_use_mutation_hit_denominator_and_explicit_coverage():
    from epizoo.inference.variant_prioritization import compare_candidate_hits

    result = compare_candidate_hits(["A", "A", "B"], ["A", "C", "C"])
    assert result["counts"]["n_shared"] == 1
    assert result["counts"]["n_mutation_hits_to_shared_genes_a"] == 2
    assert result["counts"]["n_mutation_hits_to_unique_genes_a"] == 1
    assert result["counts"]["additional_gene_percent_a"] == 50
    assert result["counts"]["additional_hit_percent_a"] == pytest.approx(100/3)
    assert result["counts"]["additional_hit_percent_b"] == pytest.approx(200/3)
    assert result["memberships"] == [
        dict(gene_id="A", candidate_a=True, candidate_b=True),
        dict(gene_id="B", candidate_a=True, candidate_b=False),
        dict(gene_id="C", candidate_a=False, candidate_b=True),
    ]
    assert compare_candidate_hits(["A"], [])["counts"]["additional_hit_percent_a"] == 100
    assert compare_candidate_hits(["A"], None)["counts"]["additional_hit_percent_a"] is None
    partial = compare_candidate_hits(["A", "B"], ["A", "C"], complete_coverage=False)
    assert partial["counts"]["n_shared"] == 1
    assert partial["counts"]["n_unique_a"] is None
    assert partial["memberships"][1] == dict(gene_id="B", candidate_a=True, candidate_b=None)


def test_original_driver_loa_sums_repeated_hits_separately_by_model():
    from epizoo.inference.variant_prioritization import aggregate_driver_hit_loa

    a = dict(result="A", population="all", selection_cancer=None, gene_id="ENSG1", gene_name="G")
    b = dict(a, result="B", directional_loa=5)
    rows = [dict(a, directional_loa=2), dict(a, directional_loa=-1), b]
    assert aggregate_driver_hit_loa(rows) == [dict(a, directional_loa=1), b]
