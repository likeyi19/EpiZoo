"""Downstream methods recovered from the EpiZoo cancer analysis notebooks."""

import csv
import gzip
import math

import pandas as pd

HUMAN_MAIN_CHROMOSOMES = tuple(f"chr{i}" for i in (*range(1, 23), "X", "Y"))
GENE_TYPES = ("protein_coding", "lncRNA")
# Explicit GENCODE v49 reconciliation from the research notebook.
CGC_V103_GENCODE_V49_SYMBOLS = {
    "H3F3A": "H3-3A", "H3F3B": "H3-3B", "CARS": "CARS1",
    "FGFR1OP": "CEP43", "HIST1H3B": "H3C2", "HIST1H4I": "H4C9",
}


def select_high_impact(directional_loa, top_fraction=0.025):
    """Compute the notebook's linear quantile and inclusive row membership."""
    if not 0 < top_fraction <= 1:
        raise ValueError("The high-impact fraction must be in (0, 1].")
    scores = pd.Series(directional_loa, dtype=float)
    if not scores.map(math.isfinite).all():
        raise ValueError("Directional LoA scores must be finite.")
    if scores.empty:
        return {"threshold": None, "high_impact": []}
    threshold = float(scores.quantile(1 - top_fraction, interpolation="linear"))
    return {"threshold": threshold, "high_impact": (scores >= threshold).tolist()}


def nearest_genes(intervals, annotation_path, *, chromosomes=HUMAN_MAIN_CHROMOSOMES,
                  gene_types=GENE_TYPES, historical_gtf_start=True):
    """Assign one native PyRanges nearest gene body per zero-based query interval.

    Intervals are [chromosome, start, end]. The aligned output includes all genes
    tied at the winning distance. The historical notebook passed raw GTF starts
    into PyRanges; set historical_gtf_start=False for standard GTF conversion.
    """
    import pyranges as pr

    columns = ["Chromosome", "Feature", "Start", "End", "Attributes"]
    with open(annotation_path, "rb") as probe:
        compression = "gzip" if probe.read(2) == b"\x1f\x8b" else None
    blocks = []
    for chunk in pd.read_csv(annotation_path, sep="\t", comment="#", header=None, compression=compression,
                             usecols=[0, 2, 3, 4, 8], chunksize=100_000):
        chunk.columns = columns
        genes = chunk[chunk["Feature"] == "gene"].copy()
        for key in ("gene_id", "gene_name", "gene_type"):
            genes[key] = genes["Attributes"].str.extract(rf'(?:^|;\s*){key} "([^"]+)"', expand=False)
        if chromosomes is not None:
            genes = genes[genes["Chromosome"].isin(chromosomes)]
        if gene_types is not None:
            genes = genes[genes["gene_type"].isin(gene_types)]
        blocks.append(genes[["Chromosome", "Start", "End", "gene_id", "gene_name"]])
    genes = pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()
    if genes.empty or genes[["gene_id", "gene_name"]].isna().any().any():
        raise ValueError("The GTF requires eligible gene features with gene_id and gene_name.")
    genes["Start"] -= int(not historical_gtf_start)
    # Raw GTF coordinates make a single-base gene feature empty in PyRanges.
    # Leave coordinate semantics to the original native operation.
    result = [{"gene_id": None, "gene_name": None, "distance": None, "ties": []} for _ in intervals]
    if not result:
        return result
    queries = pd.DataFrame(intervals, columns=["Chromosome", "Start", "End"])
    queries["query_index"] = queries.index
    mutations, genes = pr.PyRanges(queries), pr.PyRanges(genes)
    winners = mutations.nearest(genes).df
    if winners.empty:
        return result
    # Every gene that intersects a query expanded by the winning distance
    # has that distance. Native interval join retains same-start ties as well.
    windows = winners[["Chromosome", "Start", "End", "query_index"]].copy()
    windows["Start"] = (windows["Start"] - winners["Distance"]).clip(lower=0)
    windows["End"] += winners["Distance"]
    tied = pr.PyRanges(windows).join(genes).df
    ties = {}
    for row in tied.itertuples(index=False):
        ties.setdefault(row.query_index, set()).add((row.gene_id, row.gene_name))
    for row in winners.itertuples(index=False):
        distance = int(row.Distance)
        alternatives = ties.get(row.query_index, set()) | {(row.gene_id, row.gene_name)}
        result[row.query_index] = dict(
            gene_id=row.gene_id, gene_name=row.gene_name, distance=distance,
            ties=[dict(gene_id=gene_id, gene_name=name) for gene_id, name in sorted(alternatives)],
        )
    return result


def read_cgc_tier1(path, *, symbol_aliases=None):
    """Read Tier 1 members from the COSMIC Cancer Gene Census release TSV."""
    with open(path, "rb") as probe:
        opener = gzip.open if probe.read(2) == b"\x1f\x8b" else open
    aliases = symbol_aliases or {}
    with opener(path, "rt", encoding="utf-8-sig", newline="") as source:
        table = csv.DictReader(source, delimiter="\t")
        fields = {name.strip().upper().replace(" ", "_"): name for name in table.fieldnames or ()}
        if not {"GENE_SYMBOL", "TIER"} <= fields.keys():
            raise ValueError("A COSMIC Cancer Gene Census TSV requires GENE_SYMBOL and TIER columns.")
        members = []
        for row in table:
            if (row[fields["TIER"]] or "").strip() != "1":
                continue
            symbol = (row[fields["GENE_SYMBOL"]] or "").strip()
            if not symbol:
                raise ValueError("A Tier 1 COSMIC row has no gene symbol.")
            gene_id = (row.get(fields.get("COSMIC_GENE_ID")) or "").strip()
            members.append(dict(source_symbol=symbol, source_gene_id=gene_id or None,
                                gene_name=aliases.get(symbol, symbol), tier=1))
    if not members:
        raise ValueError("The supplied Cancer Gene Census has no Tier 1 members.")
    return members


def driver_gene_enrichment(high_impact, nearest_gene_names, tier1_gene_names):
    """Two-sided Fisher test over every evaluated mutation–cCRE row."""
    from scipy.stats import fisher_exact

    if len(high_impact) != len(nearest_gene_names):
        raise ValueError("Every evaluated row must have one high-impact flag and one assignment.")
    members = set(tier1_gene_names)
    a = b = c = d = 0
    for impact, gene in zip(high_impact, nearest_gene_names):
        driver = gene is not None and gene in members
        if impact:
            a += int(driver)
            b += int(not driver)
        else:
            c += int(driver)
            d += int(not driver)
    statistic, pvalue = fisher_exact([[a, b], [c, d]], alternative="two-sided")
    return dict(a=a, b=b, c=c, d=d, odds_ratio=float(statistic), p_value=float(pvalue))


def compare_candidate_hits(gene_ids_a, gene_ids_b, *, complete_coverage=True):
    """Compare gene memberships from selected mutation hits, including repeats.

    Pass one gene identifier per hit. An empty list records an evaluated group
    with no hits. None records an unevaluated group. For incomplete coverage,
    retain observed memberships and counts while leaving exclusive counts and
    percentages undefined. The additional-hit percentage uses each model's
    total selected mutation-hit count as its denominator.
    """
    from collections import Counter

    groups = (gene_ids_a, gene_ids_b)
    hits = [Counter(group) if group is not None else None for group in groups]
    keys = [set(group or ()) for group in hits]
    shared = keys[0] & keys[1]
    complete = complete_coverage and all(group is not None for group in groups)
    both_evaluated = all(group is not None for group in groups)
    counts = dict(n_shared=len(shared) if both_evaluated else None)
    for side, group, genes in zip(("a", "b"), hits, keys):
        total = sum(group.values()) if group is not None else None
        unique = genes - shared
        additional_hits = sum(group[gene] for gene in unique) if complete else None
        counts.update({
            f"n_{side}": len(genes) if group is not None else None,
            f"n_unique_{side}": len(unique) if complete else None,
            f"additional_gene_percent_{side}": 100 * len(unique) / len(genes) if complete and genes else None,
            f"n_mutation_hits_{side}": total,
            f"n_mutation_hits_to_shared_genes_{side}": sum(group[gene] for gene in shared) if both_evaluated else None,
            f"n_mutation_hits_to_unique_genes_{side}": additional_hits,
            f"additional_hit_percent_{side}": 100 * additional_hits / total if complete and total else None,
        })
    memberships = [
        dict(gene_id=gene, candidate_a=gene in keys[0] if complete or gene in keys[0] else None,
             candidate_b=gene in keys[1] if complete or gene in keys[1] else None)
        for gene in sorted(keys[0] | keys[1])
    ]
    return dict(counts=counts, memberships=memberships)


def aggregate_driver_hit_loa(hits):
    """Sum original directional LoA over supplied high-impact Tier 1 hits.

    Each record has result, population, selection_cancer, gene_id, gene_name
    and directional_loa. Repeated selected mutations contribute individually.
    A gene with no supplied hits in a model produces no model score.
    """
    group = ["result", "population", "selection_cancer", "gene_id", "gene_name"]
    if not hits:
        return []
    table = pd.DataFrame(hits)
    sums = table.groupby(group, sort=False, dropna=False, as_index=False)["directional_loa"].sum()
    sums = sums.astype(object).where(sums.notna(), None)
    return sums.to_dict("records")
