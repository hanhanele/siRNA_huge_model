#!/usr/bin/env python
from __future__ import annotations

import argparse
import html
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
import requests


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

DB_ORDER = ("hs", "mm", "rn")
DB_LABEL = {"hs": "Homo sapiens", "mm": "Mus musculus", "rn": "Rattus norvegicus"}
CELL_LINE_SPECIES_HINTS = {
    "COS7": "Chlorocebus sabaeus",
    "COS-7": "Chlorocebus sabaeus",
    "COS 7": "Chlorocebus sabaeus",
}
OPEN_COLUMNS = [
    "id",
    "publication_id",
    "gene_target_symbol_name",
    "gene_target_ncbi_id",
    "gene_target_species",
    "siRNA_duplex_id",
    "siRNA_sense_seq",
    "siRNA_antisense_seq",
    "cell_line_donor",
    "animal_model",
    "siRNA_concentration",
    "concentration_unit",
    "Transfection_method",
    "Duration_after_transfection_h",
    "modified_siRNA_sense_seq",
    "modified_siRNA_antisense_seq",
    "modified_siRNA_sense_seq_list",
    "modified_siRNA_antisense_seq_list",
    "gene_target_seq",
    "mRNA_remaining_pct",
    "print_error_flag",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fill gene_target_seq from DBCLS GGRNA/GGGenome by accession")
    parser.add_argument(
        "--merged-csv",
        default="/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/merged_step1_dedup_pending_gene_target_seq.csv",
    )
    parser.add_argument(
        "--accession-csv",
        default="/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/missing_gene_target_seq_accessions.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/gggenome_fill_v1",
    )
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--sleep", type=float, default=0.4)
    parser.add_argument("--limit", type=int, default=0, help="for smoke test; 0 means all")
    return parser.parse_args()


def clean_accession(raw: object) -> str:
    if pd.isna(raw):
        return ""
    return str(raw).strip()


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "siRNA-merge/1.0 (DBCLS GGRNA accession fetch)",
            "Accept": "application/json,text/html;q=0.9,*/*;q=0.8",
        }
    )
    return session


def request_text(session: requests.Session, url: str, timeout: float, retries: int, sleep_s: float) -> str:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, timeout=timeout)
            resp.raise_for_status()
            return resp.text
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(sleep_s * attempt)
    raise RuntimeError(f"request failed after {retries} tries: {url} :: {last_error}")


def request_json(session: requests.Session, url: str, timeout: float, retries: int, sleep_s: float) -> dict:
    text = request_text(session, url, timeout=timeout, retries=retries, sleep_s=sleep_s)
    return json.loads(text)


def accession_root(accession: str) -> str:
    return accession.split(".", 1)[0]


def choose_result(results: List[dict], accession: str) -> Optional[dict]:
    if not results:
        return None
    versioned = accession
    root = accession_root(accession)
    for result in results:
        if str(result.get("version", "")).strip() == versioned:
            return result
    for result in results:
        if str(result.get("accession", "")).strip() == root:
            return result
    return results[0]


def parse_origin_sequence_from_gbff_html(text: str) -> str:
    match = re.search(r"ORIGIN\s*</pre>\s*<pre class=seq>(.*?)</pre>", text, flags=re.S | re.I)
    if not match:
        match = re.search(r"ORIGIN(.*)//", text, flags=re.S | re.I)
        if not match:
            raise ValueError("cannot find ORIGIN block in gbff html")
        block = match.group(1)
    else:
        block = match.group(1)
    block = html.unescape(block)
    block = re.sub(r"<[^>]+>", " ", block)
    seq = "".join(re.findall(r"[ACGTUNacgtun]+", block)).upper().replace("T", "U")
    return seq


def parse_species_from_fasta_header(header: str) -> str:
    header = header.strip().lstrip(">")
    if not header:
        return ""
    parts = header.split()
    if not parts:
        return ""
    rest = parts[1:]
    if rest and rest[0].upper() == "PREDICTED:":
        rest = rest[1:]
    if len(rest) >= 2:
        return f"{rest[0]} {rest[1]}"
    return ""


def parse_fasta_text(text: str) -> tuple[str, str]:
    text = text.strip()
    if not text.startswith(">"):
        return "", ""
    lines = text.splitlines()
    header = lines[0]
    seq = "".join(re.findall(r"[ACGTUNacgtun]+", "".join(lines[1:]))).upper().replace("T", "U")
    species = parse_species_from_fasta_header(header)
    return species, seq


def fetch_ncbi_fasta_record(
    accession: str,
    session: requests.Session,
    timeout: float,
    retries: int,
    sleep_s: float,
) -> Optional[dict]:
    accession = clean_accession(accession)
    if not accession:
        return None
    fasta_url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        f"?db=nuccore&id={accession}&rettype=fasta&retmode=text"
    )
    try:
        fasta_text = request_text(session, fasta_url, timeout=timeout, retries=retries, sleep_s=sleep_s)
    except Exception:
        return None
    species, seq = parse_fasta_text(fasta_text)
    if not seq:
        return None
    return {
        "accession": accession,
        "db": "ncbi",
        "species_guess": species,
        "version": accession,
        "definition": fasta_text.splitlines()[0].lstrip(">") if fasta_text.startswith(">") else "",
        "gene_symbol": "",
        "gene_id": "",
        "expected_length": len(seq),
        "fetched_length": len(seq),
        "status": "ok",
        "gene_target_seq": seq,
        "json_url": "",
        "gbff_url": fasta_url,
        "fetch_source": "ncbi_fasta",
    }


def guess_species_from_cell_line(cell_line: object) -> str:
    if pd.isna(cell_line):
        return ""
    raw = str(cell_line).strip().upper()
    for key, species in CELL_LINE_SPECIES_HINTS.items():
        if key in raw:
            return species
    return ""


def search_ncbi_by_gene_and_species(
    accession: str,
    gene_symbol: str,
    organism: str,
    session: requests.Session,
    timeout: float,
    retries: int,
    sleep_s: float,
) -> Optional[dict]:
    accession = clean_accession(accession)
    gene_symbol = clean_accession(gene_symbol)
    organism = clean_accession(organism)
    if not accession or not gene_symbol or not organism:
        return None

    prefix = accession.split("_", 1)[0] + "_"
    term = f'{gene_symbol}[Gene Name] AND "{organism}"[Organism] AND biomol_mrna[PROP] AND srcdb_refseq[PROP]'
    search_url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        f"?db=nuccore&term={requests.utils.quote(term)}&retmode=json&retmax=20"
    )
    try:
        payload = request_json(session, search_url, timeout=timeout, retries=retries, sleep_s=sleep_s)
    except Exception:
        return None

    ids = payload.get("esearchresult", {}).get("idlist", []) or []
    for uid in ids:
        fasta_url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
            f"?db=nuccore&id={uid}&rettype=fasta&retmode=text"
        )
        try:
            fasta_text = request_text(session, fasta_url, timeout=timeout, retries=retries, sleep_s=sleep_s)
        except Exception:
            continue
        if not fasta_text.startswith(">"):
            continue
        header = fasta_text.splitlines()[0].lstrip(">")
        header_acc = header.split()[0] if header else ""
        if prefix and not header_acc.startswith(prefix):
            continue
        species, seq = parse_fasta_text(fasta_text)
        if not seq:
            continue
        return {
            "accession": accession,
            "db": "ncbi",
            "species_guess": species or organism,
            "version": header_acc or accession,
            "definition": header,
            "gene_symbol": gene_symbol,
            "gene_id": "",
            "expected_length": len(seq),
            "fetched_length": len(seq),
            "status": "ok",
            "gene_target_seq": seq,
            "json_url": search_url,
            "gbff_url": fasta_url,
            "fetch_source": "ncbi_symbol_species_fallback",
        }
    return None


def first_nonempty_value(values: Iterable[object]) -> str:
    for value in values:
        if pd.isna(value):
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def revcomp_rna(seq: str) -> str:
    return seq.upper().replace("T", "U").translate(str.maketrans("ACGU", "UGCA"))[::-1]


def best_match_len(query: str, target: str, min_k: int = 12) -> int:
    query = str(query).upper().replace("T", "U")
    target = str(target).upper().replace("T", "U")
    if not query or not target or query == "NAN" or target == "NAN":
        return 0
    upper_k = min(len(query), 24)
    for k in range(upper_k, min_k - 1, -1):
        for i in range(len(query) - k + 1):
            if query[i : i + k] in target:
                return k
    return 0


def row_match_score(row: pd.Series, target: str) -> int:
    sense = str(row.get("siRNA_sense_seq", "")).upper().replace("T", "U")
    antisense = str(row.get("siRNA_antisense_seq", "")).upper().replace("T", "U")
    queries = [sense, revcomp_rna(antisense)]
    best = 0
    for query in queries:
        if not query or query == "NAN":
            continue
        for trim_l in range(0, 3):
            for trim_r in range(0, 3):
                right = len(query) - trim_r if trim_r > 0 else len(query)
                trimmed = query[trim_l:right]
                if len(trimmed) >= 12:
                    best = max(best, best_match_len(trimmed, target))
    return best


def infer_preferred_species(cell_line: object) -> List[str]:
    if pd.isna(cell_line):
        return []
    raw = str(cell_line).strip().upper()
    if "COS7" in raw or "COS-7" in raw or "COS 7" in raw:
        return ["Chlorocebus sabaeus"]
    if "TRANSGENIC MICE" in raw or "EXPRESSING HUMAN" in raw:
        return ["Homo sapiens"]
    if "HELA" in raw or "HEPG2" in raw or "HEP3B" in raw or "HUH7" in raw or "HEK" in raw:
        return ["Homo sapiens"]
    if "NON-HUMAN HEPATOCYTES" in raw or "MONKEY" in raw or "CYNOMOLGUS" in raw or "MACACA" in raw:
        return ["Macaca fascicularis", "Macaca mulatta", "Chlorocebus sabaeus"]
    if "MOUSE" in raw or "MUS MUSCULUS" in raw or "C57BL/6" in raw:
        return ["Mus musculus"]
    if "RAT" in raw:
        return ["Rattus norvegicus"]
    return []


def accession_version_number(accession: str) -> int:
    text = clean_accession(accession)
    if "." not in text:
        return 0
    tail = text.rsplit(".", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def fill_missing_rows_without_accession(updated: pd.DataFrame) -> pd.DataFrame:
    work = updated.copy()
    if "gene_target_seq_source" not in work.columns:
        work["gene_target_seq_source"] = ""
    if "gene_target_species_source" not in work.columns:
        work["gene_target_species_source"] = ""

    known = work.loc[
        work["gene_target_ncbi_id"].fillna("").astype(str).str.strip().str.len() > 0
        & (work["gene_target_seq"].fillna("").astype(str).str.len() > 0)
    ].copy()
    missing = work.loc[work["gene_target_ncbi_id"].fillna("").astype(str).str.strip().str.len() == 0].copy()
    if missing.empty or known.empty:
        return work

    candidate_catalog: Dict[str, List[dict]] = {}
    for gene_symbol, group in known.groupby("gene_target_symbol_name", dropna=False):
        gene = clean_accession(gene_symbol)
        if not gene:
            continue
        candidates = []
        counts = group["gene_target_ncbi_id"].astype(str).value_counts().to_dict()
        dedup = group[["gene_target_ncbi_id", "gene_target_species", "gene_target_seq"]].drop_duplicates()
        for _, row in dedup.iterrows():
            acc = clean_accession(row["gene_target_ncbi_id"])
            seq = str(row["gene_target_seq"])
            species = clean_accession(row["gene_target_species"])
            if not acc or not seq:
                continue
            candidates.append(
                {
                    "accession": acc,
                    "species": species,
                    "seq": seq,
                    "count": int(counts.get(acc, 0)),
                    "version_num": accession_version_number(acc),
                }
            )
        if candidates:
            candidate_catalog[gene] = candidates

    fill_rows = []
    group_cols = ["gene_target_symbol_name", "cell_line_donor", "publication_id"]
    for group_key, group in missing.groupby(group_cols, dropna=False):
        gene_symbol = clean_accession(group_key[0])
        if not gene_symbol or gene_symbol not in candidate_catalog:
            continue
        candidates = candidate_catalog[gene_symbol]
        preferred_species = infer_preferred_species(group_key[1])
        filtered = [cand for cand in candidates if cand["species"] in preferred_species] if preferred_species else candidates
        if not filtered:
            filtered = candidates

        sample = group.head(40)
        scored = []
        for cand in filtered:
            vals = [row_match_score(row, cand["seq"]) for _, row in sample.iterrows()]
            avg_score = sum(vals) / len(vals) if vals else 0.0
            strong_hits = sum(v >= 18 for v in vals)
            max_hit = max(vals) if vals else 0
            scored.append(
                {
                    "avg_score": avg_score,
                    "strong_hits": strong_hits,
                    "max_hit": max_hit,
                    **cand,
                }
            )
        if not scored:
            continue
        top_avg = max(item["avg_score"] for item in scored)
        close = [item for item in scored if item["avg_score"] >= top_avg - 0.1]
        top_hits = max(item["strong_hits"] for item in close)
        close = [item for item in close if item["strong_hits"] >= top_hits - 1]
        chosen = max(close, key=lambda x: (x["count"], x["version_num"], x["accession"]))
        fill_rows.append((group.index, chosen))

    for indices, chosen in fill_rows:
        work.loc[indices, "gene_target_ncbi_id"] = chosen["accession"]
        work.loc[indices, "gene_target_species"] = chosen["species"]
        work.loc[indices, "gene_target_seq"] = chosen["seq"]
        work.loc[indices, "gene_target_seq_source"] = "filled_from_gene_symbol_match"
        work.loc[indices, "gene_target_species_source"] = "filled_from_gene_symbol_match"

    return work


def build_accession_context(merged: pd.DataFrame) -> Dict[str, dict]:
    context_map: Dict[str, dict] = {}
    grouped = merged.groupby("gene_target_ncbi_id", dropna=False)
    for accession, group in grouped:
        acc = clean_accession(accession)
        if not acc:
            continue
        gene_symbol = first_nonempty_value(group.get("gene_target_symbol_name", []))
        local_species = first_nonempty_value(group.get("gene_target_species", []))
        inferred_species = first_nonempty_value(guess_species_from_cell_line(x) for x in group.get("cell_line_donor", []))
        context_map[acc] = {
            "gene_symbol": gene_symbol,
            "species_hint": local_species or inferred_species,
        }
    return context_map


def build_nonempty_accession_map(merged: pd.DataFrame, column: str) -> Dict[str, str]:
    subset = merged.loc[merged[column].fillna("").astype(str).str.strip().str.len() > 0, ["gene_target_ncbi_id", column]].copy()
    subset["gene_target_ncbi_id"] = subset["gene_target_ncbi_id"].map(clean_accession)
    subset = subset.loc[subset["gene_target_ncbi_id"].str.len() > 0]
    subset = subset.drop_duplicates(subset=["gene_target_ncbi_id"], keep="first")
    return dict(zip(subset["gene_target_ncbi_id"], subset[column].astype(str)))


def fetch_accession_record(
    accession: str,
    session: requests.Session,
    timeout: float,
    retries: int,
    sleep_s: float,
    gene_symbol: str = "",
    species_hint: str = "",
) -> dict:
    accession = clean_accession(accession)
    if not accession:
        return {"accession": accession, "status": "empty_accession"}

    root = accession_root(accession)
    last_error = ""
    for db in DB_ORDER:
        try:
            json_url = f"https://ggrna.dbcls.jp/{db}/{accession}.json"
            payload = request_json(session, json_url, timeout=timeout, retries=retries, sleep_s=sleep_s)
            result = choose_result(payload.get("results", []), accession=accession)
            if result is None:
                last_error = f"no result in {db}"
                continue

            version = str(result.get("version", "")).strip() or accession
            expected_len = int(str(result.get("length", "0")) or 0)
            gbff_url = f"https://ggrna.dbcls.jp/{db}/{version}.gbff?highlight=refid%3a{root}"
            gbff_html = request_text(session, gbff_url, timeout=timeout, retries=retries, sleep_s=sleep_s)
            seq = parse_origin_sequence_from_gbff_html(gbff_html)
            if not seq:
                last_error = f"empty sequence in {db}"
                continue

            status = "ok"
            if expected_len > 0 and len(seq) != expected_len:
                status = "length_mismatch"

            return {
                "accession": accession,
                "db": db,
                "species_guess": DB_LABEL.get(db, db),
                "version": version,
                "definition": str(result.get("definition", "")),
                "gene_symbol": str(result.get("symbol", "")),
                "gene_id": str(result.get("geneid", "")),
                "expected_length": expected_len,
                "fetched_length": len(seq),
                "status": status,
                "gene_target_seq": seq,
                "json_url": json_url,
                "gbff_url": gbff_url,
                "fetch_source": "ggrna_gbff",
            }
        except Exception as exc:
            last_error = f"{db}: {exc}"
            continue

    ncbi_record = fetch_ncbi_fasta_record(
        accession=accession,
        session=session,
        timeout=timeout,
        retries=retries,
        sleep_s=sleep_s,
    )
    if ncbi_record is not None:
        return ncbi_record

    symbol_fallback = search_ncbi_by_gene_and_species(
        accession=accession,
        gene_symbol=gene_symbol,
        organism=species_hint,
        session=session,
        timeout=timeout,
        retries=retries,
        sleep_s=sleep_s,
    )
    if symbol_fallback is not None:
        return symbol_fallback

    return {
        "accession": accession,
        "db": "",
        "species_guess": species_hint,
        "version": "",
        "definition": "",
        "gene_symbol": gene_symbol,
        "gene_id": "",
        "expected_length": 0,
        "fetched_length": 0,
        "status": "failed",
        "gene_target_seq": "",
        "json_url": "",
        "gbff_url": "",
        "fetch_source": "",
        "error": last_error,
    }


def fetch_many(
    accessions: Iterable[str],
    max_workers: int,
    timeout: float,
    retries: int,
    sleep_s: float,
    context_map: Dict[str, dict],
) -> pd.DataFrame:
    accessions = [clean_accession(x) for x in accessions if clean_accession(x)]
    records: List[dict] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for accession in accessions:
            session = make_session()
            context = context_map.get(accession, {})
            futures[
                executor.submit(
                    fetch_accession_record,
                    accession,
                    session,
                    timeout,
                    retries,
                    sleep_s,
                    context.get("gene_symbol", ""),
                    context.get("species_hint", ""),
                )
            ] = accession
        for future in as_completed(futures):
            accession = futures[future]
            try:
                records.append(future.result())
            except Exception as exc:
                records.append(
                    {
                        "accession": accession,
                        "status": "failed",
                        "error": str(exc),
                        "gene_target_seq": "",
                    }
                )
                logging.exception("failed accession: %s", accession)
    return pd.DataFrame(records).sort_values("accession").reset_index(drop=True)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    merged = pd.read_csv(args.merged_csv, low_memory=False)
    missing = pd.read_csv(args.accession_csv)
    accessions = missing.iloc[:, 0].astype(str).tolist()
    if args.limit > 0:
        accessions = accessions[: args.limit]

    local_seq_map = build_nonempty_accession_map(merged, "gene_target_seq")
    local_species_map = build_nonempty_accession_map(merged, "gene_target_species")
    context_map = build_accession_context(merged)

    logging.info("fetching accessions from DBCLS/NCBI: %d", len(accessions))
    fetched = fetch_many(
        accessions=accessions,
        max_workers=args.max_workers,
        timeout=args.timeout,
        retries=args.retries,
        sleep_s=args.sleep,
        context_map=context_map,
    )

    fetched_path = output_dir / "gggenome_accession_sequences.csv"
    fetched.to_csv(fetched_path, index=False)

    seq_map = dict(local_seq_map)
    seq_source_map = {acc: "step1_existing" for acc in local_seq_map}
    species_map = dict(local_species_map)
    species_source_map = {acc: "step1_existing" for acc in local_species_map}

    for _, row in fetched.iterrows():
        accession = clean_accession(row.get("accession", ""))
        status = str(row.get("status", ""))
        seq = str(row.get("gene_target_seq", "") or "")
        species = str(row.get("species_guess", "") or "")
        fetch_source = str(row.get("fetch_source", "") or "")
        if accession and status in {"ok", "length_mismatch"} and seq:
            seq_map[accession] = seq
            seq_source_map[accession] = fetch_source or "step2_fetch"
        if accession and species:
            species_map[accession] = species
            species_source_map[accession] = fetch_source or "step2_fetch"

    updated = merged.copy()
    original_need_fill = updated["gene_target_seq"].fillna("").astype(str).str.len() == 0
    original_need_species = updated["gene_target_species"].fillna("").astype(str).str.strip().str.len() == 0
    need_fill = original_need_fill.copy()
    updated.loc[need_fill, "gene_target_seq"] = updated.loc[need_fill, "gene_target_ncbi_id"].map(lambda x: seq_map.get(clean_accession(x), ""))
    filled_now = need_fill & (updated["gene_target_seq"].fillna("").astype(str).str.len() > 0)
    if "gene_target_seq_source" in updated.columns:
        updated.loc[filled_now, "gene_target_seq_source"] = updated.loc[filled_now, "gene_target_ncbi_id"].map(
            lambda x: seq_source_map.get(clean_accession(x), "filled_from_step2")
        )

    if "gene_target_species_source" not in updated.columns:
        updated["gene_target_species_source"] = ""

    need_species = original_need_species.copy()
    updated.loc[need_species, "gene_target_species"] = updated.loc[need_species, "gene_target_ncbi_id"].map(
        lambda x: species_map.get(clean_accession(x), "")
    )
    species_filled_now = need_species & (updated["gene_target_species"].fillna("").astype(str).str.strip().str.len() > 0)
    updated.loc[species_filled_now, "gene_target_species_source"] = updated.loc[species_filled_now, "gene_target_ncbi_id"].map(
        lambda x: species_source_map.get(clean_accession(x), "filled_from_step2")
    )

    updated = fill_missing_rows_without_accession(updated)

    final_seq_missing = updated["gene_target_seq"].fillna("").astype(str).str.len() == 0
    final_species_missing = updated["gene_target_species"].fillna("").astype(str).str.strip().str.len() == 0

    unresolved = updated.loc[updated["gene_target_seq"].fillna("").astype(str).str.len() == 0, ["gene_target_ncbi_id"]].drop_duplicates()
    unresolved = unresolved.sort_values("gene_target_ncbi_id").reset_index(drop=True)

    updated_main = updated.copy()
    for col in OPEN_COLUMNS:
        if col not in updated_main.columns:
            updated_main[col] = ""
    updated_main = updated_main[OPEN_COLUMNS].copy()

    updated_path = output_dir / "merged_step2_with_gggenome_gene_target_seq.csv"
    updated_audit_path = output_dir / "merged_step2_with_gggenome_gene_target_seq.audit.csv"
    unresolved_path = output_dir / "unresolved_accessions_after_gggenome.csv"
    summary_path = output_dir / "summary_step2.json"

    updated_main.to_csv(updated_path, index=False)
    if set(updated.columns) != set(updated_main.columns):
        updated.to_csv(updated_audit_path, index=False)
    unresolved.to_csv(unresolved_path, index=False)

    summary = {
        "requested_accessions": int(len(accessions)),
        "ok_rows": int((fetched["status"] == "ok").sum()) if "status" in fetched else 0,
        "length_mismatch_rows": int((fetched["status"] == "length_mismatch").sum()) if "status" in fetched else 0,
        "failed_rows": int((fetched["status"] == "failed").sum()) if "status" in fetched else 0,
        "merged_rows": int(len(updated)),
        "filled_rows_now": int((original_need_fill & ~final_seq_missing).sum()),
        "species_filled_rows_now": int((original_need_species & ~final_species_missing).sum()),
        "remaining_unresolved_accessions": int(len(unresolved)),
        "remaining_rows_missing_gene_target_seq": int(final_seq_missing.sum()),
        "remaining_rows_missing_gene_target_species": int(final_species_missing.sum()),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[ok] fetched accession table: {fetched_path}")
    print(f"[ok] updated merged table: {updated_path}")
    if set(updated.columns) != set(updated_main.columns):
        print(f"[ok] updated merged audit table: {updated_audit_path}")
    print(f"[ok] unresolved accession table: {unresolved_path}")


if __name__ == "__main__":
    main()
