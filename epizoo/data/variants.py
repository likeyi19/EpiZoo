"""Bind observed SNVs or explicit sequence pairs to an ordered decoder vocabulary."""

from collections import defaultdict
from functools import lru_cache
from numbers import Integral
from pathlib import Path
import csv
import gzip
import re
import subprocess
import tempfile

from .ccre import extract_dna_sequences, parse_region, resolve_chrom_name


def _open_variant_text(path):
    # Managed uploads can use opaque filenames. Inspect the actual stream.
    with open(path, "rb") as probe:
        compressed = probe.read(2) == b"\x1f\x8b"
    opener = gzip.open if compressed else open
    return opener(path, "rt", encoding="utf-8-sig", newline="")


def variant_reference_metadata(path):
    """Return explicit assembly/reference declarations without reading variant rows."""
    with _open_variant_text(path) as source:
        if not source.readline(65537).startswith("##fileformat=VCF"):
            return ()
    from pysam import VariantFile

    with VariantFile(str(path)) as variants:
        declarations = []
        for record in variants.header.records:
            if record.key in ("reference", "assembly") and record.value:
                declarations.append((record.key, record.value))
            elif record.key == "contig":
                assembly = dict(record.items()).get("assembly")
                if assembly:
                    declarations.append(("contig.assembly", assembly))
    return tuple(dict.fromkeys(declarations))


def read_variants(path):
    """Read VCF (including BGZF) or headered CSV/TSV with 1-based POS.

    VCF records with several ALT alleles are expanded in source order.
    """
    with _open_variant_text(path) as source:
        header = source.readline(65537)
        if header.startswith("##fileformat=VCF"):
            from pysam import VariantFile

            with VariantFile(str(path)) as variants:
                return [
                    dict(id=record.id, chrom=record.chrom, pos=record.pos, ref=record.ref, alt=alt,
                         source_record=row, allele_index=allele)
                    for row, record in enumerate(variants, 1)
                    for allele, alt in enumerate(record.alts or (None,), 1)
                ]
        if not header or len(header) > 65536:
            raise ValueError("Variant table requires a bounded header.")
        try:
            dialect = csv.Sniffer().sniff(header, delimiters="\t,")
        except csv.Error as exc:
            raise ValueError("Choose VCF, TSV or CSV variant data.") from exc
        source.seek(0)
        reader = csv.DictReader(source, dialect=dialect)
        fields = [field.strip().lower() for field in reader.fieldnames]
        if len(set(fields)) != len(fields) or not {"chrom", "pos", "ref", "alt"} <= set(fields):
            raise ValueError("Variant table requires unique CHROM, POS, REF and ALT columns.")
        reader.fieldnames = fields
        return [dict(id=row.get("id"), chrom=row["chrom"], pos=row["pos"], ref=row["ref"],
                     alt=row["alt"], source_record=index) for index, row in enumerate(reader, 1)]


def _overlaps(queries, vocabulary, resolve):
    """Use the original research intersection and keep every correspondence."""
    matches = defaultdict(list)
    with tempfile.TemporaryDirectory(prefix="epizoo-variants-") as directory:
        root = Path(directory)
        with (root / "variants.bed").open("w") as out:
            for index, (chrom, start) in queries.items():
                out.write(f"{chrom}\t{start}\t{start + 1}\t{index}\n")
        chromosomes = {chrom for chrom, _ in queries.values()}
        with (root / "decoder.bed").open("w") as out:
            for index, ccre in enumerate(vocabulary):
                chrom, start, end = parse_region(ccre)
                try:
                    chrom = resolve(chrom)
                except (KeyError, ValueError):
                    continue
                if chrom in chromosomes:
                    out.write(f"{chrom}\t{start}\t{end}\t{index}\n")
        with (root / "overlap.tsv").open("w") as out:
            subprocess.run(["bedtools", "intersect", "-wa", "-wb", "-a", str(root / "variants.bed"),
                            "-b", str(root / "decoder.bed")], stdout=out, check=True)
        with (root / "overlap.tsv").open() as source:
            for line in source:
                parts = line.rstrip("\n").split("\t")
                matches[int(parts[3])].append(int(parts[7]))
    return matches


def prepare_variants(variants, vocabulary, fasta_path=None, fai_path=None):
    """Prepare 1-based SNVs or explicit DNA pairs bound to zero-based cCREs.

    Vocabulary order is the decoder axis. A genomic record uses chrom, pos,
    ref and alt. A direct record uses ccre, ref_sequence and alt_sequence.
    Input ordinals and supplied IDs are preserved, including unscored records.
    """
    vocabulary = tuple(vocabulary)
    by_name = {ccre: index for index, ccre in enumerate(vocabulary)}
    if not vocabulary or len(by_name) != len(vocabulary):
        raise ValueError("The decoder vocabulary must contain unique cCRE identities.")
    prepared = []
    unscored = []
    genomic = {}
    queries = {}
    for index, variant in enumerate(variants):
        row = dict(variant, input_index=index)
        row["id"] = row.get("id") or f"variant-{index + 1}"
        if any(key in row for key in ("ccre", "ref_sequence", "alt_sequence")):
            key = row.get("ccre")
            if not isinstance(key, str) or key not in by_name:
                unscored.append(dict(row, reason="ccre_outside_decoder_vocabulary"))
                continue
            ref, alt = (str(row.get(field) or "").upper() for field in ("ref_sequence", "alt_sequence"))
            if not all(re.fullmatch("[ACGTN]+", seq) for seq in (ref, alt)) or ref == alt:
                unscored.append(dict(row, reason="invalid_sequence_pair"))
                continue
            prepared.append(dict(row, mut_idx=by_name[key], ref_sequence=ref, alt_sequence=alt))
            continue

        chrom, pos = row.get("chrom"), row.get("pos")
        if "start" in row or "end" in row:
            start, end = row.get("start"), row.get("end")
            if (pos is not None or type(start) is not int or type(end) is not int
                    or start < 0 or end != start + 1):
                unscored.append(dict(row, reason="invalid_coordinate"))
                continue
            pos = start + 1
        if isinstance(pos, str) and pos.isascii() and pos.isdecimal():
            pos = int(pos)
        ref = str(row.get("ref") or "").upper()
        alt = str(row.get("alt") or "").upper()
        row.update(pos=pos, ref=ref, alt=alt)
        if (not isinstance(chrom, str) or not chrom or re.search(r"\s", chrom)
                or isinstance(pos, bool) or not isinstance(pos, Integral) or pos < 1):
            unscored.append(dict(row, reason="invalid_coordinate"))
        elif len(ref) != 1 or len(alt) != 1 or ref not in "ACGT" or alt not in "ACGT" or alt == ref:
            unscored.append(dict(row, reason="unsupported_snv_alleles"))
        else:
            row["pos"] = int(pos)
            genomic[index] = row
            queries[index] = (chrom, pos - 1)

    if queries:
        if fasta_path is None:
            raise ValueError("Genomic SNVs require an indexed reference FASTA.")
        from pyfaidx import Fasta

        options = {"indexname": str(fai_path), "build_index": False, "rebuild": False} if fai_path else {}
        with Fasta(str(fasta_path), sequence_always_upper=True, strict_bounds=True, **options) as fasta:
            @lru_cache(maxsize=None)
            def resolve(chrom):
                return resolve_chrom_name(chrom, fasta, require_unique=True)

            for index, (chrom, start) in list(queries.items()):
                row = genomic[index]
                try:
                    chrom = resolve(chrom)
                except ValueError:
                    unscored.append(dict(row, reason="ambiguous_reference_contig"))
                    del queries[index]
                    continue
                except KeyError:
                    unscored.append(dict(row, reason="coordinate_outside_reference"))
                    del queries[index]
                    continue
                row["resolved_chrom"] = chrom
                if start >= len(fasta[chrom]):
                    unscored.append(dict(row, reason="coordinate_outside_reference"))
                    del queries[index]
                elif str(fasta[chrom][start:start + 1]) != row["ref"]:
                    unscored.append(dict(row, reason="reference_allele_mismatch"))
                    del queries[index]
                else:
                    queries[index] = (chrom, start)
            matches = _overlaps(queries, vocabulary, resolve) if queries else {}
            bindings = []
            for index, (_, position) in queries.items():
                row = genomic[index]
                if not matches.get(index):
                    unscored.append(dict(row, reason="no_effective_ccre_overlap"))
                for mut_idx in matches.get(index, ()):
                    region = vocabulary[mut_idx]
                    chrom, start, end = parse_region(region)
                    chrom = resolve(chrom)
                    if end > len(fasta[chrom]):
                        unscored.append(dict(row, ccre=region, reason="ccre_outside_reference"))
                    else:
                        bindings.append((row, position - start, mut_idx, region, f"{chrom}:{start}-{end}"))

        regions = tuple(dict.fromkeys(binding[4] for binding in bindings))
        if regions:
            sequences = dict(zip(regions, extract_dna_sequences(
                str(fasta_path), regions, fix_chrom_name=False, show_progress=False, fai_path=fai_path,
            )))
            for row, offset, mut_idx, region, reference_region in bindings:
                reference = sequences[reference_region]
                alternative = reference[:offset] + row["alt"] + reference[offset + 1:]
                prepared.append(dict(row, ccre=region, reference_ccre=reference_region, mut_idx=mut_idx,
                                     offset=offset, ref_sequence=reference, alt_sequence=alternative))
    return {
        "scored_candidates": sorted(prepared, key=lambda row: (row["input_index"], row["mut_idx"])),
        "unscored": sorted(unscored, key=lambda row: row["input_index"]),
    }
