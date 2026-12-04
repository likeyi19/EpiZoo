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

MAF_FIELDS = {"chromosome", "start_position", "end_position", "reference_allele", "tumor_seq_allele2"}
NONCODING_MAF_CLASSES = frozenset(("IGR", "Intron", "5'UTR", "3'UTR", "5'Flank", "3'Flank"))


def _table_header(source, header):
    while header.startswith("#") and len(header) <= 65536:
        header = source.readline(65537)
    if not header or len(header) > 65536:
        raise ValueError("Variant table requires a bounded header.")
    return header


def _maf_fields(header):
    fields = [field.strip().lower() for field in header.split("\t")]
    if MAF_FIELDS <= set(fields):
        if len(set(fields)) != len(fields):
            raise ValueError("MAF field names must be unique.")
        return fields
    return None


def _maf_position(value):
    return int(value) if value and value.isascii() and value.isdecimal() else None


def _maf_records(source, fields, cancer_type):
    for index, row in enumerate(csv.DictReader(source, delimiter="\t", fieldnames=fields), 1):
        observed = row.get("cancer_type") or row.get("project_id") or row.get("project")
        if observed and cancer_type and observed.removeprefix("TCGA-") != cancer_type.removeprefix("TCGA-"):
            raise ValueError("The declared MAF cancer type conflicts with a source row.")
        yield dict(
            id=row.get("mutation_id") or row.get("dbsnp_rs") or None,
            chrom=row["chromosome"], pos=_maf_position(row["start_position"]),
            maf_end=_maf_position(row["end_position"]), ref=row["reference_allele"],
            alt=row["tumor_seq_allele2"], source_record=index, source_format="maf",
            source_assembly=row.get("ncbi_build") or None, cancer_type=observed or cancer_type,
            sample=row.get("tumor_sample_barcode") or None,
            variant_classification=row.get("variant_classification") or None,
        )


def _open_variant_text(path):
    # Managed uploads can use opaque filenames. Inspect the actual stream.
    with open(path, "rb") as probe:
        compressed = probe.read(2) == b"\x1f\x8b"
    opener = gzip.open if compressed else open
    return opener(path, "rt", encoding="utf-8-sig", newline="")


def variant_reference_metadata(path):
    """Return explicit assembly/reference declarations without reading variant rows."""
    with _open_variant_text(path) as source:
        header = source.readline(65537)
        if not header.startswith("##fileformat=VCF"):
            fields = _maf_fields(_table_header(source, header))
            if fields is None or "ncbi_build" not in fields:
                return ()
            return tuple(dict.fromkeys(("maf.ncbi_build", row["source_assembly"])
                         for row in _maf_records(source, fields, None) if row["source_assembly"]))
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


def read_variants(path, *, maf_cancer_type=None):
    """Read VCF, headered CSV/TSV with 1-based POS, or GDC-style MAF.

    MAF uses Tumor_Seq_Allele2 and retains the original inclusive end,
    source row, classification, cancer or project field, and sample barcode.
    A file-level cancer label can come from an external GDC manifest.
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
        header = _table_header(source, header)
        fields = _maf_fields(header)
        if fields is not None:
            return list(_maf_records(source, fields, maf_cancer_type))
        if maf_cancer_type is not None:
            raise ValueError("A MAF cancer type requires a MAF variant table.")
        try:
            dialect = csv.Sniffer().sniff(header, delimiters="\t,")
        except csv.Error as exc:
            raise ValueError("Choose VCF, TSV or CSV variant data.") from exc
        fields = [field.strip().lower() for field in next(csv.reader([header], dialect=dialect))]
        reader = csv.DictReader(source, fieldnames=fields, dialect=dialect)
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
            for index, (chrom, start, end) in queries.items():
                out.write(f"{chrom}\t{start}\t{end}\t{index}\n")
        chromosomes = {chrom for chrom, _, _ in queries.values()}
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


def prepare_variants(variants, vocabulary, fasta_path=None, fai_path=None, *, maf_deduplication=False):
    """Prepare 1-based SNVs or explicit DNA pairs bound to zero-based cCREs.

    Vocabulary order is the decoder axis. A genomic record uses chrom, pos,
    ref and alt. A direct record uses ccre, ref_sequence and alt_sequence.
    Input ordinals and supplied IDs are preserved, including unscored records.
    Set maf_deduplication for the recovered noncoding MAF selection and
    deduplication by genomic interval, REF, ALT, cancer and classification.
    Duplicate source observations remain in unscored evidence and on the
    representative. The default evaluates each MAF observation independently.
    """
    vocabulary = tuple(vocabulary)
    by_name = {ccre: index for index, ccre in enumerate(vocabulary)}
    if not vocabulary or len(by_name) != len(vocabulary):
        raise ValueError("The decoder vocabulary must contain unique cCRE identities.")
    prepared = []
    unscored = []
    genomic = {}
    queries = {}
    representatives = {}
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
        maf = row.get("source_format") == "maf"
        if maf and maf_deduplication:
            if row.get("variant_classification") not in NONCODING_MAF_CLASSES:
                unscored.append(dict(row, reason="outside_research_noncoding_maf_classes"))
                continue
            if not row.get("cancer_type"):
                raise ValueError("Research MAF selection requires an observed or explicitly declared cancer type.")
            chrom_key = chrom.removeprefix("chr") if isinstance(chrom, str) else chrom
            key = (chrom_key, pos, row["maf_end"], ref, alt,
                   row["cancer_type"].removeprefix("TCGA-"), row["variant_classification"])
            if key in representatives:
                representative = representatives[key]
                representative.setdefault("duplicate_source_records", []).append(row["source_record"])
                unscored.append(dict(row, reason="duplicate_research_maf_observation",
                                     representative_input_index=representative["input_index"]))
                continue
            representatives[key] = row
        if (not isinstance(chrom, str) or not chrom or re.search(r"\s", chrom)
                or isinstance(pos, bool) or not isinstance(pos, Integral) or pos < 1):
            unscored.append(dict(row, reason="invalid_coordinate"))
        elif maf:
            end = row["maf_end"]
            if end is None or end < pos:
                unscored.append(dict(row, reason="invalid_maf_interval"))
            elif (not all(re.fullmatch(r"[ACGT]+|-", allele) for allele in (ref, alt)) or ref == alt
                  or ref != "-" and len(ref) != end - pos + 1):
                unscored.append(dict(row, reason="unsupported_maf_alleles_or_span"))
            else:
                genomic[index] = row
                queries[index] = (chrom, pos - 1, end)
        elif len(ref) != 1 or len(alt) != 1 or ref not in "ACGT" or alt not in "ACGT" or alt == ref:
            unscored.append(dict(row, reason="unsupported_snv_alleles"))
        else:
            row["pos"] = int(pos)
            genomic[index] = row
            queries[index] = (chrom, pos - 1, pos)

    if queries:
        if fasta_path is None:
            raise ValueError("Genomic SNVs require an indexed reference FASTA.")
        from pyfaidx import Fasta

        options = {"indexname": str(fai_path), "build_index": False, "rebuild": False} if fai_path else {}
        with Fasta(str(fasta_path), sequence_always_upper=True, strict_bounds=True, **options) as fasta:
            @lru_cache(maxsize=None)
            def resolve(chrom):
                return resolve_chrom_name(chrom, fasta, require_unique=True)

            for index, (chrom, start, end) in list(queries.items()):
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
                if end > len(fasta[chrom]):
                    unscored.append(dict(row, reason="coordinate_outside_reference"))
                    del queries[index]
                elif row["ref"] != "-" and str(fasta[chrom][start:end]) != row["ref"]:
                    unscored.append(dict(row, reason="reference_allele_mismatch"))
                    del queries[index]
                else:
                    queries[index] = (chrom, start, end)
            matches = _overlaps(queries, vocabulary, resolve) if queries else {}
            bindings = []
            for index, (_, position, stop) in queries.items():
                row = genomic[index]
                edit_start, edit_end = position, stop
                if row["ref"] == "-":
                    edit_start += int(stop - position > 1)
                    edit_end = edit_start
                if not matches.get(index):
                    unscored.append(dict(row, reason="no_effective_ccre_overlap"))
                for mut_idx in matches.get(index, ()):
                    region = vocabulary[mut_idx]
                    chrom, start, end = parse_region(region)
                    chrom = resolve(chrom)
                    if end > len(fasta[chrom]):
                        unscored.append(dict(row, ccre=region, reason="ccre_outside_reference"))
                    elif not start <= edit_start <= edit_end <= end:
                        unscored.append(dict(row, ccre=region, reason="variant_edit_outside_ccre"))
                    else:
                        bindings.append((row, edit_start - start, edit_end - start, mut_idx,
                                         region, f"{chrom}:{start}-{end}"))

        regions = tuple(dict.fromkeys(binding[5] for binding in bindings))
        if regions:
            sequences = dict(zip(regions, extract_dna_sequences(
                str(fasta_path), regions, fix_chrom_name=False, show_progress=False, fai_path=fai_path,
            )))
            for row, offset, edit_end, mut_idx, region, reference_region in bindings:
                reference = sequences[reference_region]
                alt = "" if row["alt"] == "-" else row["alt"]
                alternative = reference[:offset] + alt + reference[edit_end:]
                if not alternative:
                    unscored.append(dict(row, ccre=region, reason="empty_alternative_sequence"))
                    continue
                edit = {"offset": offset}
                if row.get("source_format") == "maf":
                    edit.update(edit_start_offset=offset, edit_end_offset=edit_end)
                    if edit_end - offset != 1 or len(alt) != 1:
                        del edit["offset"]
                prepared.append(dict(row, ccre=region, reference_ccre=reference_region, mut_idx=mut_idx,
                                     ref_sequence=reference, alt_sequence=alternative, **edit))
    return {
        "scored_candidates": sorted(prepared, key=lambda row: (row["input_index"], row["mut_idx"])),
        "unscored": sorted(unscored, key=lambda row: row["input_index"]),
    }
