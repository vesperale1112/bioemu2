#!/usr/bin/env python3
"""Evaluate BioEmu2 on the 31-RNA matched-window 5-frame benchmark (formal_windows_31.csv).

Protocol alignment with RNAConformer / ATMOS / RNADysNet:
- Reads ``formal_windows_31.csv`` (31 validation RNAs x 5 windows = 155 windows).
- Groups windows by ``rna_id`` and creates ``EmuSession(system, model, mode="equilibrium")``
  ONCE per RNA so trunk embeddings are computed once and reused across all
  windows x offsets x samples for that RNA.
- For each window ``[f0, f1, f2, f3, f4]`` (100 ps stride), samples ``--n-samples``
  (default 8) independent endpoints from true ``f0`` at ``lag_time_ns = 0.1, 0.2, 0.3, 0.4``
  using ``EDMSampler(num_steps=50)`` with adaptive ``batch_size`` and OOM fallback.
- Scores every prediction (with canonical base label restored on residue 0) and
  the first-frame copy baseline (``f0`` vs ``f1..f4``) with parallel ``USalign`` in RNA mode,
  plus heavy-atom geometry diagnostics (``bond_mae_vs_f0``, ``o3p_max_dev_vs_f0``,
  ``clashes_per_1k_atoms`` < 1.5 A excluding 1-2 & 1-3 bonded pairs, and
  ``severe_nonlocal_overlap`` < 1.1 A non-neighbor residues).
- Emits ``structure_metrics.csv``, ``per_rna.csv``, ``summary.json``, and
  ``evaluation_report.md`` with All-31, ``>=50 nt`` (20-RNA Flow-matched), and
  ``<50 nt`` (11-RNA) RNA-balanced summaries, per-offset breakdowns, sample-mean
  and best-of-K metrics, paired deltas vs Copy-f0, and 95% RNA-level bootstrap CIs.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any, Mapping, Sequence

import biotite.structure as bs
import mdtraj as md
import numpy as np
import torch
from biotite.structure.io.pdb import PDBFile
from scipy.spatial import cKDTree

from bioemu2 import (
    EDMSampler,
    EmuSession,
    ModifiedResidue,
    RNA,
    System,
    load_model,
    map_cif_atom_order,
)
from bioemu2.structure.preparation import prepare_sampling_inputs

DEFAULT_WINDOWS_CSV = Path(__file__).resolve().parent / "formal_windows_31.csv"

RNA_TERMINAL_CCD: dict[str, str] = {"A": "ADN", "C": "CTN", "G": "GMP", "U": "URI"}

RNA_BASE_ALIAS: dict[str, str] = {
    "A": "A",
    "C": "C",
    "G": "G",
    "U": "U",
    "RA": "A",
    "RC": "C",
    "RG": "G",
    "RU": "U",
    "ADE": "A",
    "CYT": "C",
    "GUA": "G",
    "URA": "U",
}

SOLVENT_AND_ION_RESNAMES: frozenset[str] = frozenset(
    {
        "HOH",
        "WAT",
        "SOL",
        "TIP3",
        "TIP4",
        "SPC",
        "DOD",
        "NA",
        "K",
        "MG",
        "CL",
        "CA",
        "ZN",
        "MN",
        "FE",
        "CU",
        "NI",
        "CO",
        "CS",
        "LI",
        "RB",
        "SR",
        "BA",
        "NH4",
        "SOD",
        "POT",
        "CLA",
        "NA+",
        "K+",
        "CL-",
        "MG2+",
        "ION",
    }
)

TIMESTAMP_RE = re.compile(r"_(\d+)ps\.pdb$", re.IGNORECASE)

STRUCTURE_METRICS_COLUMNS: list[str] = [
    "rna_id",
    "n_tokens",
    "window_frame_indices",
    "frame_offset",
    "offset_ps",
    "lag_ns",
    "target_frame_index",
    "sample_idx",
    "tm_prediction_normalized",
    "tm_reference_normalized",
    "rmsd",
    "aligned_residues",
    "baseline_tm_prediction_normalized",
    "baseline_tm_reference_normalized",
    "baseline_rmsd",
    "tm_improvement",
    "rmsd_reduction",
    "bond_mae_vs_f0",
    "o3p_max_dev_vs_f0",
    "clashes_per_1k_atoms",
    "severe_nonlocal_overlap_pairs",
    "severe_nonlocal_overlap_atom_fraction",
    "prediction_path",
    "reference_path",
]


@dataclass(frozen=True)
class FrameEntry:
    index: int
    time_ps: int
    member_name: str


@dataclass(frozen=True)
class TrajectorySource:
    rna_id: str
    kind: str  # "zip" or "dir"
    path: Path
    frames: list[FrameEntry]

    def read_frames_bytes(self, frame_indices: Sequence[int]) -> dict[int, bytes]:
        out: dict[int, bytes] = {}
        unique_indices = sorted(set(frame_indices))
        if self.kind == "zip":
            with zipfile.ZipFile(self.path, "r") as zf:
                for idx in unique_indices:
                    out[idx] = zf.read(self.frames[idx].member_name)
        else:
            for idx in unique_indices:
                out[idx] = (self.path / self.frames[idx].member_name).read_bytes()
        return out


@dataclass(frozen=True)
class TopologyGeometry:
    bond_pairs: np.ndarray  # int64[N_bonds, 2]
    o3p_pairs: np.ndarray  # int64[N_o3p, 2]
    excluded_12_13_pairs: frozenset[tuple[int, int]]
    atom_residue_indices: np.ndarray  # int32[N_atoms]


def deterministic_seed(*parts: object) -> int:
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def parse_rna_ids(raw: list[str] | None) -> list[str]:
    if not raw:
        return []
    result: list[str] = []
    seen: set[str] = set()
    for item in raw:
        for token in item.split(","):
            rna_id = token.strip()
            if rna_id and rna_id not in seen:
                result.append(rna_id)
                seen.add(rna_id)
    return result


def resolve_usalign_binary(explicit: Path | None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    env_bin = os.environ.get("USALIGN_BIN", "").strip()
    if env_bin:
        candidates.append(Path(env_bin))
    which_bin = shutil.which("USalign") or shutil.which("usalign")
    if which_bin:
        candidates.append(Path(which_bin))
    candidates.extend(
        [
            Path("/scratch/csiv212/competitor/USalign"),
            Path("/nfs/home/svu/csiv212/projects/USalign"),
        ]
    )
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "USalign executable not found. Pass --usalign /path/to/USalign or set USALIGN_BIN."
    )


def read_windows_csv(path: Path) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    with path.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            rna_id = str(row["rna_id"]).strip()
            win_str = str(row["window_frame_indices"]).strip()
            frames = [int(x.strip()) for x in win_str.split(",") if x.strip()]
            if len(frames) < 2 or frames != sorted(set(frames)):
                raise ValueError(f"Invalid window frame indices for {rna_id}: {frames}")
            norm_key = ",".join(str(x) for x in frames)
            if (rna_id, norm_key) in seen_pairs:
                raise ValueError(f"Duplicate window row for {rna_id}: {norm_key}")
            seen_pairs.add((rna_id, norm_key))
            windows.append(
                {
                    "rna_id": rna_id,
                    "n_tokens": int(row["n_tokens"]),
                    "frames": frames,
                    "window_frame_indices": norm_key,
                }
            )
    if not windows:
        raise ValueError(f"No evaluation windows found in {path}")
    return windows


def read_manifest_records(path: Path, rna_ids: set[str]) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rna_id = str(rec["rna_id"]).strip()
            if rna_id in rna_ids:
                if rna_id in records:
                    raise ValueError(f"Duplicate manifest entry for {rna_id}: {path}")
                records[rna_id] = rec
    return records


def _is_hidden_member(member_name: str) -> bool:
    parts = Path(member_name).parts
    return any(p == "__MACOSX" or p.startswith(".") for p in parts)


def _verify_strictly_increasing_times(rna_id: str, times_ps: list[int], source: Path) -> None:
    for prev, curr in zip(times_ps, times_ps[1:]):
        if curr <= prev:
            raise ValueError(
                f"Non-strictly-increasing timestamps in {rna_id} ({source}): "
                f"{prev} ps followed by {curr} ps"
            )


def discover_trajectory_source(
    rna_id: str,
    archive_root: Path,
    manifest_record: dict[str, Any] | None = None,
) -> TrajectorySource:
    """Resolve an RNA trajectory from <rna_id>.zip, <rna_id>/ directory, or manifest."""
    if manifest_record is not None:
        raw_arch_path = Path(manifest_record["archive_path"])
        candidate = archive_root / raw_arch_path.name
        if not candidate.exists() and raw_arch_path.exists():
            candidate = raw_arch_path
        if candidate.is_file() and candidate.suffix.lower() == ".zip":
            expected_size = manifest_record.get("archive_size_bytes")
            if expected_size is not None and candidate.stat().st_size != int(expected_size):
                raise ValueError(
                    f"Archive size mismatch for {rna_id}: expected {expected_size}, "
                    f"got {candidate.stat().st_size} ({candidate})"
                )
            raw_frames = manifest_record.get("frames") or []
            if not raw_frames:
                raise ValueError(f"Manifest record for {rna_id} has no frames")
            frames = [
                FrameEntry(
                    index=idx,
                    time_ps=int(round(float(fr["time_ps"]))),
                    member_name=str(fr["member_name"]),
                )
                for idx, fr in enumerate(raw_frames)
            ]
            return TrajectorySource(rna_id=rna_id, kind="zip", path=candidate, frames=frames)

    zip_candidates = [archive_root / f"{rna_id}.zip"]
    dir_candidates = [archive_root / rna_id]
    if not rna_id.endswith("_decoys"):
        zip_candidates.append(archive_root / f"{rna_id}_decoys.zip")
        dir_candidates.append(archive_root / f"{rna_id}_decoys")

    for zp in zip_candidates:
        if zp.is_file():
            parsed: list[tuple[int, str]] = []
            with zipfile.ZipFile(zp, "r") as zf:
                for name in zf.namelist():
                    if name.endswith("/") or _is_hidden_member(name):
                        continue
                    match = TIMESTAMP_RE.search(Path(name).name)
                    if match is not None:
                        parsed.append((int(match.group(1)), name))
            if not parsed:
                raise ValueError(f"No *_<time>ps.pdb frames found in zip archive: {zp}")
            parsed.sort(key=lambda item: (item[0], item[1]))
            _verify_strictly_increasing_times(rna_id, [t for t, _ in parsed], zp)
            frames = [
                FrameEntry(index=idx, time_ps=t, member_name=m)
                for idx, (t, m) in enumerate(parsed)
            ]
            return TrajectorySource(rna_id=rna_id, kind="zip", path=zp, frames=frames)

    for dp in dir_candidates:
        if dp.is_dir():
            parsed = []
            for p in dp.rglob("*.pdb"):
                if not p.is_file():
                    continue
                rel = p.relative_to(dp).as_posix()
                if _is_hidden_member(rel):
                    continue
                match = TIMESTAMP_RE.search(p.name)
                if match is not None:
                    parsed.append((int(match.group(1)), rel))
            if not parsed:
                raise ValueError(f"No *_<time>ps.pdb frames found in directory: {dp}")
            parsed.sort(key=lambda item: (item[0], item[1]))
            _verify_strictly_increasing_times(rna_id, [t for t, _ in parsed], dp)
            frames = [
                FrameEntry(index=idx, time_ps=t, member_name=m)
                for idx, (t, m) in enumerate(parsed)
            ]
            return TrajectorySource(rna_id=rna_id, kind="dir", path=dp, frames=frames)

    raise FileNotFoundError(
        f"Could not locate RNA trajectory for {rna_id} under {archive_root} "
        f"(checked {rna_id}.zip and {rna_id}/)"
    )


def _is_hydrogen_mask(atoms: bs.AtomArray) -> np.ndarray:
    elements = np.char.upper(np.char.strip(atoms.element.astype(str)))
    atom_names = np.char.upper(np.char.strip(atoms.atom_name.astype(str)))
    by_elem = (elements == "H") | (elements == "D")
    missing_elem = elements == ""
    by_name = np.array(
        [
            bool(name) and (name[0] == "H" or (len(name) >= 2 and name[0].isdigit() and name[1] == "H"))
            for name in atom_names
        ],
        dtype=bool,
    )
    return by_elem | (missing_elem & by_name)


def clean_gromacs_rna_atoms(pdb_text: str) -> tuple[bs.AtomArray, str, str]:
    """Parse GROMACS 5'-OH RNA PDB into a clean heavy-atom AtomArray.

    - Strips hydrogens, waters, and ions.
    - Normalizes single chain to ``A`` and maps ``O1P -> OP1``, ``O2P -> OP2``.
    - Splits residues via ``bs.get_residue_starts`` BEFORE clearing ``ins_code``
      and renumbers ``res_id`` sequentially ``1..N`` (fixes insertion codes like
      ``7VNV_1_A_decoys`` residue ``17a``).
    - Labels residue 0 with its unphosphorylated 5'-OH nucleoside CCD
      (``A->ADN``, ``C->CTN``, ``G->GMP``, ``U->URI``).
    """
    atoms = PDBFile.read(StringIO(pdb_text)).get_structure(model=1)
    if len(atoms) == 0:
        raise ValueError("Input PDB contains zero atoms")

    res_names_upper = np.char.upper(np.char.strip(atoms.res_name.astype(str)))
    solvent_ion_mask = np.isin(res_names_upper, list(SOLVENT_AND_ION_RESNAMES))
    hydrogen_mask = _is_hydrogen_mask(atoms)
    atoms = atoms[(~hydrogen_mask) & (~solvent_ion_mask)]
    if len(atoms) == 0:
        raise ValueError("No heavy polymer atoms remain after stripping H/water/ions")

    unique_chains = {str(c) for c in atoms.chain_id}
    if len(unique_chains) != 1:
        raise ValueError(f"Expected a single RNA chain, found chains={sorted(unique_chains)}")
    atoms.chain_id[:] = "A"

    stripped_anames = np.char.strip(atoms.atom_name.astype(str))
    atoms.atom_name[:] = stripped_anames
    atoms.atom_name[atoms.atom_name == "O1P"] = "OP1"
    atoms.atom_name[atoms.atom_name == "O2P"] = "OP2"

    # Detect residues while ins_code is still intact so insertion codes split cleanly.
    starts = bs.get_residue_starts(atoms, add_exclusive_stop=True)
    n_residues = len(starts) - 1
    if n_residues < 2:
        raise ValueError(f"At least two RNA residues are required, found {n_residues}")

    if atoms.res_name.dtype.kind == "U" and atoms.res_name.dtype.itemsize < 12:
        atoms.set_annotation("res_name", atoms.res_name.astype("<U5"))
    new_res_ids = np.empty(len(atoms), dtype=atoms.res_id.dtype)
    seq_chars: list[str] = []
    for res_idx, (s, e) in enumerate(zip(starts[:-1], starts[1:]), start=1):
        new_res_ids[s:e] = res_idx
        raw_res = str(atoms.res_name[s]).strip().upper()
        canon = RNA_BASE_ALIAS.get(raw_res)
        if canon is None:
            raise ValueError(
                f"Unsupported non-canonical RNA residue {raw_res!r} at sequential index {res_idx}"
            )
        atoms.res_name[s:e] = canon
        seq_chars.append(canon)

    atoms.res_id[:] = new_res_ids
    atoms.ins_code[:] = ""
    sequence = "".join(seq_chars)

    first_names = set(str(x) for x in atoms.atom_name[: starts[1]])
    if {"P", "OP1", "OP2"} & first_names:
        raise ValueError(
            f"Expected an unphosphorylated 5'-OH terminus, found {sorted({'P', 'OP1', 'OP2'} & first_names)}"
        )

    ccd = RNA_TERMINAL_CCD[sequence[0]]
    atoms.res_name[: starts[1]] = ccd
    return atoms, sequence, ccd


def prepare_system_and_initial(
    pdb_text: str,
    expected_tokens: int,
) -> tuple[str, str, System, md.Trajectory, md.Topology]:
    atoms, sequence, ccd = clean_gromacs_rna_atoms(pdb_text)
    if len(sequence) != expected_tokens:
        raise ValueError(
            f"Unexpected RNA sequence length: expected {expected_tokens}, got {len(sequence)}"
        )
    system = System(
        [RNA(sequence=sequence, asym_ids=["A"], mods=[ModifiedResidue(res_id=1, ccd_code=ccd)])]
    )
    initial = map_cif_atom_order(system, atoms)
    if initial.n_atoms != len(atoms):
        raise ValueError(
            f"Atom mapping dropped atoms: {len(atoms)} input vs {initial.n_atoms} system"
        )
    topology, _ = prepare_sampling_inputs(system, device=torch.device("cpu"))
    if initial.topology != topology:
        raise ValueError("Mapped initial topology differs from propagation topology")
    has_first_bond = any(
        {a.residue.index, b.residue.index} == {0, 1} and {a.name, b.name} == {"O3'", "P"}
        for a, b in topology.bonds
    )
    if not has_first_bond:
        raise ValueError("First phosphodiester bond (O3'[0] - P[1]) is missing")
    if not np.isfinite(initial.xyz).all():
        raise ValueError("Non-finite input coordinates in frame 0")
    return sequence, ccd, system, initial, topology


def map_window_initial(
    pdb_text: str,
    *,
    system: System,
    expected_sequence: str,
    expected_ccd: str,
    expected_topology: md.Topology,
) -> md.Trajectory:
    atoms, sequence, ccd = clean_gromacs_rna_atoms(pdb_text)
    if sequence != expected_sequence or ccd != expected_ccd:
        raise ValueError(
            f"Window frame 0 sequence mismatch: expected len={len(expected_sequence)} "
            f"ccd={expected_ccd}, got len={len(sequence)} ccd={ccd}"
        )
    initial = map_cif_atom_order(system, atoms)
    if initial.n_atoms != len(atoms):
        raise ValueError(
            f"Atom mapping dropped atoms: {len(atoms)} input vs {initial.n_atoms} system"
        )
    if initial.topology != expected_topology:
        raise ValueError("Mapped window topology differs from RNA system topology")
    if not np.isfinite(initial.xyz).all():
        raise ValueError("Non-finite coordinates in window frame 0")
    return initial


def extract_topology_geometry(topology: md.Topology) -> TopologyGeometry:
    """Build covalent bond pairs, consecutive O3'-P pairs, and 1-2/1-3 excluded pairs."""
    n_atoms = topology.n_atoms
    bond_set: set[tuple[int, int]] = set()
    adjacency: list[set[int]] = [set() for _ in range(n_atoms)]

    for atom_a, atom_b in topology.bonds:
        i, j = int(atom_a.index), int(atom_b.index)
        if i == j or i < 0 or j < 0 or i >= n_atoms or j >= n_atoms:
            continue
        pair = (i, j) if i < j else (j, i)
        bond_set.add(pair)
        adjacency[i].add(j)
        adjacency[j].add(i)

    o3_by_chain_res: dict[tuple[int, int], int] = {}
    p_by_chain_res: dict[tuple[int, int], int] = {}
    atom_res_indices = np.empty(n_atoms, dtype=np.int32)
    for atom in topology.atoms:
        idx = int(atom.index)
        res_idx = int(atom.residue.index)
        chain_idx = int(atom.residue.chain.index)
        atom_res_indices[idx] = res_idx
        aname = str(atom.name).strip()
        if aname == "O3'":
            o3_by_chain_res[(chain_idx, res_idx)] = idx
        elif aname == "P":
            p_by_chain_res[(chain_idx, res_idx)] = idx

    o3p_list: list[tuple[int, int]] = []
    for (chain_idx, res_idx), o3_idx in sorted(o3_by_chain_res.items()):
        p_idx = p_by_chain_res.get((chain_idx, res_idx + 1))
        if p_idx is not None:
            o3p_list.append((o3_idx, p_idx))
            pair = (o3_idx, p_idx) if o3_idx < p_idx else (p_idx, o3_idx)
            bond_set.add(pair)
            adjacency[o3_idx].add(p_idx)
            adjacency[p_idx].add(o3_idx)

    # Exclude 1-2 (bonded) and 1-3 (angle-bonded) pairs from non-bonded clash checks.
    excluded: set[tuple[int, int]] = set(bond_set)
    for center in range(n_atoms):
        neighbors = sorted(adjacency[center])
        deg = len(neighbors)
        for a_i in range(deg):
            u = neighbors[a_i]
            for b_i in range(a_i + 1, deg):
                v = neighbors[b_i]
                excluded.add((u, v) if u < v else (v, u))

    bond_pairs = (
        np.asarray(sorted(bond_set), dtype=np.int64)
        if bond_set
        else np.zeros((0, 2), dtype=np.int64)
    )
    o3p_pairs = (
        np.asarray(o3p_list, dtype=np.int64)
        if o3p_list
        else np.zeros((0, 2), dtype=np.int64)
    )
    return TopologyGeometry(
        bond_pairs=bond_pairs,
        o3p_pairs=o3p_pairs,
        excluded_12_13_pairs=frozenset(excluded),
        atom_residue_indices=atom_res_indices,
    )


def compute_geometry_diagnostics(
    pred_coords_angstrom: np.ndarray,
    ref_f0_coords_angstrom: np.ndarray,
    geom: TopologyGeometry,
    clash_cutoff: float = 1.5,
    severe_overlap_cutoff: float = 1.1,
) -> dict[str, float | int]:
    """Compute heavy-atom geometry diagnostics (in Angstroms) for one predicted frame."""
    pred = np.asarray(pred_coords_angstrom, dtype=np.float64)
    ref0 = np.asarray(ref_f0_coords_angstrom, dtype=np.float64)
    n_atoms = int(pred.shape[0])

    if not np.isfinite(pred).all() or not np.isfinite(ref0).all():
        return {
            "bond_mae_vs_f0": float("nan"),
            "o3p_max_dev_vs_f0": float("nan"),
            "clashes_per_1k_atoms": float("nan"),
            "severe_nonlocal_overlap_pairs": -1,
            "severe_nonlocal_overlap_atom_fraction": float("nan"),
        }

    # 1. Covalent heavy-atom bond MAE vs frame 0
    if len(geom.bond_pairs) > 0:
        pred_len = np.linalg.norm(
            pred[geom.bond_pairs[:, 0]] - pred[geom.bond_pairs[:, 1]], axis=-1
        )
        ref_len = np.linalg.norm(
            ref0[geom.bond_pairs[:, 0]] - ref0[geom.bond_pairs[:, 1]], axis=-1
        )
        bond_mae = float(np.mean(np.abs(pred_len - ref_len)))
    else:
        bond_mae = float("nan")

    # 2. Consecutive O3'-P phosphodiester max deviation vs frame 0
    if len(geom.o3p_pairs) > 0:
        pred_o3p = np.linalg.norm(
            pred[geom.o3p_pairs[:, 0]] - pred[geom.o3p_pairs[:, 1]], axis=-1
        )
        ref_o3p = np.linalg.norm(
            ref0[geom.o3p_pairs[:, 0]] - ref0[geom.o3p_pairs[:, 1]], axis=-1
        )
        o3p_max_dev = float(np.max(np.abs(pred_o3p - ref_o3p)))
    else:
        o3p_max_dev = float("nan")

    # 3. Non-bonded heavy-atom clashes (< 1.5 A, excluding 1-2 & 1-3 bonded pairs)
    tree = cKDTree(pred)
    clash_count = 0
    for i, j in tree.query_pairs(r=clash_cutoff):
        pair = (i, j) if i < j else (j, i)
        if pair not in geom.excluded_12_13_pairs:
            clash_count += 1
    clashes_per_1k = float(clash_count) * 1000.0 / float(n_atoms) if n_atoms >= 2 else 0.0

    # 4. Severe non-local overlap (< 1.1 A across non-neighbor residues |res_i - res_j| > 1)
    overlap_candidates = tree.query_pairs(r=severe_overlap_cutoff, output_type="ndarray")
    if len(overlap_candidates) > 0:
        res_diff = np.abs(
            geom.atom_residue_indices[overlap_candidates[:, 0]]
            - geom.atom_residue_indices[overlap_candidates[:, 1]]
        )
        overlap_candidates = overlap_candidates[res_diff > 1]
    severe_pairs = int(len(overlap_candidates))
    severe_atoms = int(len(np.unique(overlap_candidates))) if severe_pairs > 0 else 0
    severe_frac = float(severe_atoms) / float(n_atoms) if n_atoms > 0 else 0.0

    return {
        "bond_mae_vs_f0": bond_mae,
        "o3p_max_dev_vs_f0": o3p_max_dev,
        "clashes_per_1k_atoms": clashes_per_1k,
        "severe_nonlocal_overlap_pairs": severe_pairs,
        "severe_nonlocal_overlap_atom_fraction": severe_frac,
    }


def write_scoring_pdb(frame: md.Trajectory, sequence: str, output: Path) -> None:
    """Restore canonical base name on residue 0 in scoring PDB so USalign recognizes every residue."""
    output.parent.mkdir(parents=True, exist_ok=True)
    topology = frame.topology.copy()
    topology.residue(0).name = sequence[0]
    for chain in topology.chains:
        chain.chain_id = "A"
    for res_idx, residue in enumerate(topology.residues, start=1):
        residue.resSeq = res_idx
    tmp_path = output.with_name(f".{output.name}.tmp")
    md.Trajectory(frame.xyz[:1].copy(), topology).save_pdb(str(tmp_path))
    os.replace(tmp_path, output)


def run_usalign(binary: Path, prediction: Path, reference: Path) -> dict[str, Any]:
    result = subprocess.run(
        [str(binary), str(prediction), str(reference), "-mol", "RNA", "-outfmt", "2"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(
            f"USalign exited with code {result.returncode} for {prediction} vs {reference}: {detail}"
        )
    for line in result.stdout.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) < 5:
            fields = line.split()
        if len(fields) >= 5:
            return {
                "tm_prediction_normalized": float(fields[2]),
                "tm_reference_normalized": float(fields[3]),
                "rmsd": float(fields[4]),
                "aligned_residues": int(fields[10]) if len(fields) > 10 else -1,
            }
    raise RuntimeError(
        f"Cannot parse USalign output for {prediction} vs {reference}: {result.stdout!r}"
    )


def choose_batch_size(requested: int, n_tokens: int) -> int:
    bs = max(1, int(requested))
    if n_tokens > 350:
        bs = min(bs, 1)
    elif n_tokens > 200:
        bs = min(bs, 2)
    return bs


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def propagate_with_oom_fallback(
    session: EmuSession,
    initial: md.Trajectory,
    *,
    n_samples: int,
    lag_time_ns: float,
    batch_size: int,
    sampler: EDMSampler,
    seed: int,
    rna_id: str,
) -> tuple[md.Trajectory, int]:
    """Propagate n_samples endpoints with automatic OOM fallback to batch_size=1."""
    x0 = initial[[0] * n_samples]
    effective_bs = max(1, min(int(batch_size), int(n_samples)))
    try:
        generated = session.propagate(
            x0,
            lag_time_ns=lag_time_ns,
            batch_size=effective_bs,
            sampler=sampler,
            seed=seed,
            progress=False,
        )
        return generated, effective_bs
    except RuntimeError as exc:
        if _is_cuda_oom(exc) and effective_bs > 1:
            print(
                f"[WARN] CUDA OOM on {rna_id} at batch_size={effective_bs}; "
                f"clearing cache and retrying with batch_size=1.",
                flush=True,
            )
            gc.collect()
            torch.cuda.empty_cache()
            generated = session.propagate(
                x0,
                lag_time_ns=lag_time_ns,
                batch_size=1,
                sampler=sampler,
                seed=seed,
                progress=False,
            )
            return generated, 1
        raise


def write_csv_atomic(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(fieldnames) if fieldnames is not None else list(rows[0].keys())
    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, path)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(json.dumps(_sanitize_json(payload), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _finite_mean(values: Sequence[float]) -> float:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(statistics.fmean(clean)) if clean else float("nan")


def _bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 5000,
    seed: int = 2026,
) -> list[float]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return [float("nan"), float("nan")]
    if len(clean) == 1:
        return [clean[0], clean[0]]
    rng = random.Random(seed)
    k = len(clean)
    boot = sorted(statistics.fmean(rng.choices(clean, k=k)) for _ in range(n_resamples))
    lo_idx = max(0, int(0.025 * n_resamples))
    hi_idx = min(n_resamples - 1, int(0.975 * n_resamples))
    return [float(boot[lo_idx]), float(boot[hi_idx])]


def aggregate_evaluation_results(
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 2026,
    metadata: Mapping[str, Any] | None = None,
    failures: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Aggregate per-(window, offset, sample) rows into per_rna.csv, summary.json, and markdown report."""
    if not rows:
        raise ValueError("Cannot aggregate empty evaluation results.")

    grouped: dict[tuple[str, str, int], list[Mapping[str, Any]]] = defaultdict(list)
    rna_n_tokens: dict[str, int] = {}
    for row in rows:
        rna_id = str(row["rna_id"])
        win_key = str(row["window_frame_indices"])
        offset = int(row["frame_offset"])
        rna_n_tokens[rna_id] = int(row["n_tokens"])
        grouped[(rna_id, win_key, offset)].append(row)

    target_records: list[dict[str, Any]] = []
    for (rna_id, win_key, offset), samples in sorted(grouped.items()):
        tm_ref_vals = [float(s["tm_reference_normalized"]) for s in samples]
        tm_pred_vals = [float(s["tm_prediction_normalized"]) for s in samples]
        rmsd_vals = [float(s["rmsd"]) for s in samples]
        bond_vals = [float(s["bond_mae_vs_f0"]) for s in samples]
        o3p_vals = [float(s["o3p_max_dev_vs_f0"]) for s in samples]
        clash_vals = [float(s["clashes_per_1k_atoms"]) for s in samples]
        sev_frac_vals = [
            float(s.get("severe_nonlocal_overlap_atom_fraction", float("nan")))
            for s in samples
        ]

        base_tm_ref = float(samples[0]["baseline_tm_reference_normalized"])
        base_tm_pred = float(samples[0]["baseline_tm_prediction_normalized"])
        base_rmsd = float(samples[0]["baseline_rmsd"])

        mean_tm_ref = _finite_mean(tm_ref_vals)
        mean_tm_pred = _finite_mean(tm_pred_vals)
        mean_rmsd = _finite_mean(rmsd_vals)

        finite_tm = [(i, v) for i, v in enumerate(tm_ref_vals) if math.isfinite(v)]
        if finite_tm:
            best_tm_idx, best_tm_ref = max(finite_tm, key=lambda pair: pair[1])
            best_tm_paired_rmsd = rmsd_vals[best_tm_idx]
        else:
            best_tm_ref = float("nan")
            best_tm_paired_rmsd = float("nan")

        finite_rmsd = [v for v in rmsd_vals if math.isfinite(v)]
        best_rmsd = min(finite_rmsd) if finite_rmsd else float("nan")

        target_records.append(
            {
                "rna_id": rna_id,
                "n_tokens": rna_n_tokens[rna_id],
                "window_frame_indices": win_key,
                "frame_offset": offset,
                "offset_ps": int(round(float(samples[0].get("offset_ps", offset * 100)))),
                "n_samples": len(samples),
                "sample_mean_tm_ref": mean_tm_ref,
                "sample_mean_tm_pred": mean_tm_pred,
                "sample_mean_rmsd": mean_rmsd,
                "best_of_k_tm_ref": best_tm_ref,
                "best_of_k_tm_paired_rmsd": best_tm_paired_rmsd,
                "best_of_k_rmsd": best_rmsd,
                "baseline_tm_ref": base_tm_ref,
                "baseline_tm_pred": base_tm_pred,
                "baseline_rmsd": base_rmsd,
                "sample_mean_tm_improvement": mean_tm_ref - base_tm_ref,
                "sample_mean_rmsd_reduction": base_rmsd - mean_rmsd,
                "best_of_k_tm_improvement": best_tm_ref - base_tm_ref,
                "best_of_k_rmsd_reduction": base_rmsd - best_rmsd,
                "bond_mae_vs_f0": _finite_mean(bond_vals),
                "o3p_max_dev_vs_f0": _finite_mean(o3p_vals),
                "clashes_per_1k_atoms": _finite_mean(clash_vals),
                "severe_nonlocal_overlap_atom_fraction": _finite_mean(sev_frac_vals),
            }
        )

    metric_keys = [
        "sample_mean_tm_ref",
        "sample_mean_tm_pred",
        "sample_mean_rmsd",
        "best_of_k_tm_ref",
        "best_of_k_tm_paired_rmsd",
        "best_of_k_rmsd",
        "baseline_tm_ref",
        "baseline_rmsd",
        "sample_mean_tm_improvement",
        "sample_mean_rmsd_reduction",
        "best_of_k_tm_improvement",
        "best_of_k_rmsd_reduction",
        "bond_mae_vs_f0",
        "o3p_max_dev_vs_f0",
        "clashes_per_1k_atoms",
        "severe_nonlocal_overlap_atom_fraction",
    ]

    def _summarize_subset(subset_records: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset_records:
            return {"rna_count": 0, "window_count": 0, "target_count": 0}

        by_rna: dict[str, list[dict[str, Any]]] = defaultdict(list)
        unique_windows: set[tuple[str, str]] = set()
        for rec in subset_records:
            by_rna[rec["rna_id"]].append(rec)
            unique_windows.add((rec["rna_id"], rec["window_frame_indices"]))

        rna_means: dict[str, dict[str, float]] = {}
        for rna_id, recs in by_rna.items():
            rna_means[rna_id] = {k: _finite_mean([r[k] for r in recs]) for k in metric_keys}

        ordered_rnas = sorted(rna_means.keys())
        out: dict[str, Any] = {
            "rna_count": len(ordered_rnas),
            "window_count": len(unique_windows),
            "target_count": len(subset_records),
        }
        for k in metric_keys:
            out[f"rna_mean_{k}"] = _finite_mean([rna_means[r][k] for r in ordered_rnas])
        out["bootstrap_95_sample_mean_tm_improvement"] = _bootstrap_ci(
            [rna_means[r]["sample_mean_tm_improvement"] for r in ordered_rnas],
            seed=seed,
        )
        out["bootstrap_95_best_of_k_tm_improvement"] = _bootstrap_ci(
            [rna_means[r]["best_of_k_tm_improvement"] for r in ordered_rnas],
            seed=seed + 1,
        )

        per_offset: dict[str, dict[str, Any]] = {}
        offsets = sorted({rec["frame_offset"] for rec in subset_records})
        for offset in offsets:
            off_recs = [rec for rec in subset_records if rec["frame_offset"] == offset]
            off_by_rna: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for rec in off_recs:
                off_by_rna[rec["rna_id"]].append(rec)
            off_ps = off_recs[0]["offset_ps"]
            off_label = f"+{off_ps}ps"
            off_summary: dict[str, Any] = {
                "frame_offset": offset,
                "offset_ps": off_ps,
                "rna_count": len(off_by_rna),
                "window_count": len(off_recs),
            }
            for k in metric_keys:
                off_summary[k] = _finite_mean(
                    [_finite_mean([r[k] for r in r_list]) for r_list in off_by_rna.values()]
                )
            per_offset[off_label] = off_summary
        out["per_offset"] = per_offset
        return out

    by_rna_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in target_records:
        by_rna_all[rec["rna_id"]].append(rec)

    per_rna_rows: list[dict[str, Any]] = []
    for rna_id in sorted(by_rna_all.keys(), key=lambda r: (rna_n_tokens[r], r)):
        recs = by_rna_all[rna_id]
        n_tok = rna_n_tokens[rna_id]
        n_win = len({r["window_frame_indices"] for r in recs})
        per_rna_rows.append(
            {
                "rna_id": rna_id,
                "n_tokens": n_tok,
                "length_bucket": "ge_50_nt" if n_tok >= 50 else "lt_50_nt",
                "window_count": n_win,
                "target_count": len(recs),
                "sample_mean_tm_ref": _finite_mean([r["sample_mean_tm_ref"] for r in recs]),
                "best_of_k_tm_ref": _finite_mean([r["best_of_k_tm_ref"] for r in recs]),
                "baseline_tm_ref": _finite_mean([r["baseline_tm_ref"] for r in recs]),
                "sample_mean_tm_improvement": _finite_mean(
                    [r["sample_mean_tm_improvement"] for r in recs]
                ),
                "best_of_k_tm_improvement": _finite_mean(
                    [r["best_of_k_tm_improvement"] for r in recs]
                ),
                "sample_mean_rmsd": _finite_mean([r["sample_mean_rmsd"] for r in recs]),
                "best_of_k_rmsd": _finite_mean([r["best_of_k_rmsd"] for r in recs]),
                "baseline_rmsd": _finite_mean([r["baseline_rmsd"] for r in recs]),
                "sample_mean_rmsd_reduction": _finite_mean(
                    [r["sample_mean_rmsd_reduction"] for r in recs]
                ),
                "best_of_k_rmsd_reduction": _finite_mean(
                    [r["best_of_k_rmsd_reduction"] for r in recs]
                ),
                "bond_mae_vs_f0": _finite_mean([r["bond_mae_vs_f0"] for r in recs]),
                "o3p_max_dev_vs_f0": _finite_mean([r["o3p_max_dev_vs_f0"] for r in recs]),
                "clashes_per_1k_atoms": _finite_mean([r["clashes_per_1k_atoms"] for r in recs]),
                "severe_nonlocal_overlap_atom_fraction": _finite_mean(
                    [r["severe_nonlocal_overlap_atom_fraction"] for r in recs]
                ),
            }
        )

    subsets = {
        "all": _summarize_subset(target_records),
        "ge_50_nt": _summarize_subset([r for r in target_records if r["n_tokens"] >= 50]),
        "lt_50_nt": _summarize_subset([r for r in target_records if r["n_tokens"] < 50]),
    }

    summary: dict[str, Any] = {
        "protocol": "BioEmu2_RNA_5frame_independent_endpoints_100ps",
        "tm_normalization": "reference",
        "baseline": "first_frame_copy (frame 0 vs frames 1..4)",
        "metadata": dict(metadata or {}),
        "failures": dict(failures or {}),
        "subsets": subsets,
    }

    def _fmt(v: float, signed: bool = False) -> str:
        if v is None or not math.isfinite(float(v)):
            return "nan"
        return f"{v:+.4f}" if signed else f"{v:.4f}"

    md_lines = [
        "# BioEmu2 RNA 5-Frame Temporal Evaluation Report",
        "",
        "Task: given true frame 0 (`t = 0 ps`) of each matched window (`formal_windows_31.csv`), "
        "sample independent propagation endpoints at `+100, +200, +300, +400 ps` (`lag_time_ns = 0.1, 0.2, 0.3, 0.4`).",
        "",
        "> Note: BioEmu2 lags `0.1–0.4 ns` are below its documented `1–1000 ns` training regime; "
        "5'-OH GROMACS termini use modified unphosphorylated nucleoside CCDs (`ADN`/`CTN`/`GMP`/`URI`), "
        "with canonical base labels restored on residue 0 for USalign scoring.",
        "",
        "## Subset Summary (RNA-Balanced Means)",
        "",
        "| Subset | RNAs | Windows | Mean TM | Best-of-K TM | Copy-f0 TM | ΔTM (Mean) | ΔTM (Best-of-K) | Mean RMSD (Å) | Best-of-K RMSD (Å) | Copy-f0 RMSD (Å) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, name in [
        ("all", "All RNAs"),
        ("ge_50_nt", ">=50 nt (Flow-matched)"),
        ("lt_50_nt", "<50 nt"),
    ]:
        s = subsets[label]
        if s["rna_count"] == 0:
            continue
        md_lines.append(
            f"| {name} | {s['rna_count']} | {s['window_count']} | "
            f"{_fmt(s['rna_mean_sample_mean_tm_ref'])} | "
            f"{_fmt(s['rna_mean_best_of_k_tm_ref'])} | "
            f"{_fmt(s['rna_mean_baseline_tm_ref'])} | "
            f"{_fmt(s['rna_mean_sample_mean_tm_improvement'], signed=True)} | "
            f"{_fmt(s['rna_mean_best_of_k_tm_improvement'], signed=True)} | "
            f"{_fmt(s['rna_mean_sample_mean_rmsd'])} | "
            f"{_fmt(s['rna_mean_best_of_k_rmsd'])} | "
            f"{_fmt(s['rna_mean_baseline_rmsd'])} |"
        )

    for label, title in [
        ("all", "All RNAs"),
        ("ge_50_nt", ">=50 nt Subset"),
        ("lt_50_nt", "<50 nt Subset"),
    ]:
        s = subsets[label]
        if s["rna_count"] == 0:
            continue
        ci_mean = s["bootstrap_95_sample_mean_tm_improvement"]
        ci_best = s["bootstrap_95_best_of_k_tm_improvement"]
        md_lines.extend(
            [
                "",
                f"### {title} — Per-Offset Breakdown & Geometry",
                "",
                f"- RNA bootstrap 95% CI ΔTM (sample-mean): [{_fmt(ci_mean[0], True)}, {_fmt(ci_mean[1], True)}]",
                f"- RNA bootstrap 95% CI ΔTM (best-of-K): [{_fmt(ci_best[0], True)}, {_fmt(ci_best[1], True)}]",
                f"- Geometry: bond MAE vs f0 = {_fmt(s['rna_mean_bond_mae_vs_f0'])} Å, "
                f"O3'-P max dev vs f0 = {_fmt(s['rna_mean_o3p_max_dev_vs_f0'])} Å, "
                f"clashes (<1.5 Å) = {_fmt(s['rna_mean_clashes_per_1k_atoms'])} / 1k heavy atoms, "
                f"severe non-local overlap (<1.1 Å) atom fraction = {_fmt(s['rna_mean_severe_nonlocal_overlap_atom_fraction'])}",
                "",
                "| Offset | Mean TM | Best-of-K TM | Copy-f0 TM | ΔTM (Mean) | ΔTM (Best-of-K) | Mean RMSD (Å) | Best-of-K RMSD (Å) | Copy-f0 RMSD (Å) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for off_label, off in s["per_offset"].items():
            md_lines.append(
                f"| {off_label} | {_fmt(off['sample_mean_tm_ref'])} | "
                f"{_fmt(off['best_of_k_tm_ref'])} | {_fmt(off['baseline_tm_ref'])} | "
                f"{_fmt(off['sample_mean_tm_improvement'], True)} | "
                f"{_fmt(off['best_of_k_tm_improvement'], True)} | "
                f"{_fmt(off['sample_mean_rmsd'])} | {_fmt(off['best_of_k_rmsd'])} | "
                f"{_fmt(off['baseline_rmsd'])} |"
            )

    if failures:
        md_lines.extend(["", "## Failures", ""])
        for rna_id, reason in sorted(failures.items()):
            md_lines.append(f"- `{rna_id}`: {reason}")

    report_md = "\n".join(md_lines) + "\n"
    return per_rna_rows, summary, report_md


def load_resumed_rows(
    metrics_csv: Path,
    expected_window_targets: Mapping[tuple[str, str], int],
    n_samples: int,
) -> tuple[list[dict[str, Any]], set[tuple[str, str]]]:
    """Load completed windows from an existing structure_metrics.csv for --resume."""
    if not metrics_csv.is_file():
        return [], set()

    int_fields = {
        "n_tokens",
        "frame_offset",
        "offset_ps",
        "target_frame_index",
        "sample_idx",
        "aligned_residues",
        "severe_nonlocal_overlap_pairs",
    }
    float_fields = {
        "lag_ns",
        "tm_prediction_normalized",
        "tm_reference_normalized",
        "rmsd",
        "baseline_tm_prediction_normalized",
        "baseline_tm_reference_normalized",
        "baseline_rmsd",
        "tm_improvement",
        "rmsd_reduction",
        "bond_mae_vs_f0",
        "o3p_max_dev_vs_f0",
        "clashes_per_1k_atoms",
        "severe_nonlocal_overlap_atom_fraction",
    }

    by_win: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    with metrics_csv.open("r", newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            parsed: dict[str, Any] = dict(raw)
            for col in int_fields:
                if col in parsed and parsed[col] != "":
                    parsed[col] = int(float(parsed[col]))
            for col in float_fields:
                if col in parsed and parsed[col] != "":
                    parsed[col] = float(parsed[col])
            key = (str(parsed["rna_id"]), str(parsed["window_frame_indices"]))
            by_win[key].append(parsed)

    kept_rows: list[dict[str, Any]] = []
    completed: set[tuple[str, str]] = set()
    for key, win_rows in by_win.items():
        target_count = expected_window_targets.get(key)
        if target_count is None:
            continue
        expected_pairs = {
            (offset, s_idx)
            for offset in range(1, target_count + 1)
            for s_idx in range(n_samples)
        }
        observed_pairs = {(int(r["frame_offset"]), int(r["sample_idx"])) for r in win_rows}
        if expected_pairs.issubset(observed_pairs):
            # Keep exactly the expected (offset, sample_idx) pairs (deduplicated).
            dedup: dict[tuple[int, int], dict[str, Any]] = {}
            for r in win_rows:
                pair = (int(r["frame_offset"]), int(r["sample_idx"]))
                if pair in expected_pairs:
                    dedup[pair] = r
            for pair in sorted(dedup.keys()):
                kept_rows.append(dedup[pair])
            completed.add(key)

    return kept_rows, completed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--windows",
        type=Path,
        default=DEFAULT_WINDOWS_CSV,
        help=f"Path to windows CSV (default: {DEFAULT_WINDOWS_CSV}).",
    )
    parser.add_argument(
        "--archive-root",
        type=Path,
        required=True,
        help="Root directory containing <rna_id>.zip archives or <rna_id>/ PDB directories.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional trajectory_manifest.jsonl (auto-discovers from --archive-root if omitted).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to BioEmu2 checkpoint.ckpt (required unless --prepare-only).",
    )
    parser.add_argument(
        "--usalign",
        type=Path,
        default=None,
        help="Path to USalign executable (required unless --prepare-only).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for metrics, reports, references, and predictions.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=8,
        help="Number of independent samples per (window, offset) (default: 8).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="Number of EDM diffusion steps (default: 50).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Base propagation batch size (auto-clamped to <=2 for >200 nt and 1 for >350 nt; default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Base deterministic seed (default: 2026).",
    )
    parser.add_argument(
        "--num-usalign-workers",
        type=int,
        default=8,
        help="Number of worker threads for parallel USalign scoring (default: 8).",
    )
    parser.add_argument(
        "--rna-ids",
        type=str,
        nargs="+",
        default=None,
        help="Optional subset of RNA IDs to evaluate (space or comma separated).",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="Optional cap on total evaluation windows.",
    )
    parser.add_argument(
        "--max-rnas",
        type=int,
        default=None,
        help="Optional cap on unique RNAs (applied after ascending length sort).",
    )
    parser.add_argument(
        "--max-targets",
        type=int,
        default=None,
        help="Optional cap on future target offsets per window (default: all 4).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing output directory, skipping already-completed windows.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Quick smoke test: 2 windows, 2 samples per offset, 10 diffusion steps.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Validate windows, archive discovery, and initial RNA preparation on CPU only.",
    )
    args = parser.parse_args()

    if args.smoke:
        if args.max_windows is None:
            args.max_windows = 2
        args.n_samples = 2
        args.steps = 10

    if args.n_samples < 1 or args.steps < 1 or args.batch_size < 1 or args.num_usalign_workers < 1:
        parser.error("--n-samples, --steps, --batch-size, and --num-usalign-workers must be >= 1")
    if args.max_windows is not None and args.max_windows < 1:
        parser.error("--max-windows must be >= 1")
    if args.max_rnas is not None and args.max_rnas < 1:
        parser.error("--max-rnas must be >= 1")
    if args.max_targets is not None and args.max_targets < 1:
        parser.error("--max-targets must be >= 1")
    if not args.prepare_only and args.checkpoint is None:
        parser.error("--checkpoint is required unless --prepare-only is set")

    usalign_bin = None if args.prepare_only else resolve_usalign_binary(args.usalign)

    metrics_csv_path = args.output / "structure_metrics.csv"
    if not args.resume and metrics_csv_path.exists():
        raise FileExistsError(
            f"Output directory already contains {metrics_csv_path}. "
            f"Pass --resume to continue or choose a fresh --output directory."
        )
    args.output.mkdir(parents=True, exist_ok=True)

    windows = read_windows_csv(args.windows)
    filter_rnas = set(parse_rna_ids(args.rna_ids))
    if filter_rnas:
        windows = [w for w in windows if w["rna_id"] in filter_rnas]
    if args.max_windows is not None:
        windows = windows[: args.max_windows]
    if not windows:
        raise ValueError("No windows selected after filtering.")

    windows_by_rna: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rna_n_tokens: dict[str, int] = {}
    for w in windows:
        windows_by_rna[w["rna_id"]].append(w)
        rna_n_tokens[w["rna_id"]] = w["n_tokens"]

    ordered_rnas = sorted(windows_by_rna.keys(), key=lambda r: (rna_n_tokens[r], r))
    if args.max_rnas is not None:
        ordered_rnas = ordered_rnas[: args.max_rnas]
        windows_by_rna = {r: windows_by_rna[r] for r in ordered_rnas}

    expected_window_targets: dict[tuple[str, str], int] = {}
    for rna_id in ordered_rnas:
        for w in windows_by_rna[rna_id]:
            t_count = len(w["frames"]) - 1
            if args.max_targets is not None:
                t_count = min(t_count, args.max_targets)
            expected_window_targets[(rna_id, w["window_frame_indices"])] = t_count

    manifest_records: dict[str, dict[str, Any]] = {}
    if args.manifest is not None and args.manifest.is_file():
        manifest_records = read_manifest_records(args.manifest, set(ordered_rnas))

    all_rows: list[dict[str, Any]] = []
    completed_windows: set[tuple[str, str]] = set()
    if args.resume:
        all_rows, completed_windows = load_resumed_rows(
            metrics_csv_path, expected_window_targets, args.n_samples
        )
        if completed_windows:
            print(
                f"[resume] Loaded {len(all_rows)} rows across "
                f"{len(completed_windows)} completed windows from {metrics_csv_path}",
                flush=True,
            )

    failures: dict[str, str] = {}
    t_eval_start = time.time()

    def build_metadata() -> dict[str, Any]:
        return {
            "model": "bioemu2",
            "checkpoint": str(args.checkpoint) if args.checkpoint is not None else None,
            "windows_csv": str(args.windows),
            "archive_root": str(args.archive_root),
            "usalign_binary": str(usalign_bin) if usalign_bin is not None else None,
            "n_samples": int(args.n_samples),
            "steps": int(args.steps),
            "base_batch_size": int(args.batch_size),
            "seed": int(args.seed),
            "smoke": bool(args.smoke),
            "resumed": bool(args.resume),
            "selected_rnas": len(ordered_rnas),
            "selected_windows": sum(len(windows_by_rna[r]) for r in ordered_rnas),
            "elapsed_seconds": round(time.time() - t_eval_start, 2),
        }

    def save_reports() -> None:
        if not all_rows:
            return
        per_rna_rows, summary, report_md = aggregate_evaluation_results(
            all_rows,
            seed=args.seed,
            metadata=build_metadata(),
            failures=failures,
        )
        write_csv_atomic(args.output / "per_rna.csv", per_rna_rows)
        write_json_atomic(args.output / "summary.json", summary)
        write_text_atomic(args.output / "evaluation_report.md", report_md)

    if args.prepare_only:
        ok = 0
        for rna_id in ordered_rnas:
            rna_wins = windows_by_rna[rna_id]
            try:
                source = discover_trajectory_source(
                    rna_id, args.archive_root, manifest_record=manifest_records.get(rna_id)
                )
                needed_frames = sorted({idx for w in rna_wins for idx in w["frames"]})
                frame_bytes = source.read_frames_bytes(needed_frames)
                first_f0_text = frame_bytes[rna_wins[0]["frames"][0]].decode("utf-8", errors="replace")
                sequence, ccd, system, initial0, expected_topo = prepare_system_and_initial(
                    first_f0_text, rna_n_tokens[rna_id]
                )
                geom = extract_topology_geometry(expected_topo)
                for w in rna_wins[1:]:
                    f0_text = frame_bytes[w["frames"][0]].decode("utf-8", errors="replace")
                    map_window_initial(
                        f0_text,
                        system=system,
                        expected_sequence=sequence,
                        expected_ccd=ccd,
                        expected_topology=expected_topo,
                    )
                ok += 1
                print(
                    f"[prepare-only OK] {rna_id}: L={len(sequence)} A={initial0.n_atoms} "
                    f"bonds={len(geom.bond_pairs)} o3p={len(geom.o3p_pairs)} "
                    f"windows={len(rna_wins)} source={source.kind}",
                    flush=True,
                )
            except Exception as exc:
                failures[rna_id] = f"{type(exc).__name__}: {exc}"
                print(f"[prepare-only FAIL] {rna_id}: {failures[rna_id]}", flush=True)
        write_json_atomic(
            args.output / "prepare_only_summary.json",
            {"ok_rnas": ok, "total_rnas": len(ordered_rnas), "failures": failures},
        )
        if failures:
            raise RuntimeError(f"Preparation failed for {len(failures)} RNAs: {failures}")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for BioEmu2 evaluation.")

    print(
        f"[init] Loading BioEmu2 checkpoint={args.checkpoint} "
        f"gpu={torch.cuda.get_device_name(0)} "
        f"rnas={len(ordered_rnas)} windows={sum(len(windows_by_rna[r]) for r in ordered_rnas)} "
        f"n_samples={args.n_samples} steps={args.steps} batch_size={args.batch_size}",
        flush=True,
    )
    model = load_model(checkpoint_path=args.checkpoint, device="cuda")
    if not model.supports_propagation:
        raise RuntimeError(f"Checkpoint does not support propagation: {args.checkpoint}")
    sampler = EDMSampler(num_steps=args.steps)

    baseline_cache: dict[tuple[str, int, int], dict[str, Any]] = {}

    for rna_idx, rna_id in enumerate(ordered_rnas, start=1):
        rna_wins = windows_by_rna[rna_id]
        n_tokens = rna_n_tokens[rna_id]
        pending_wins = [
            w for w in rna_wins if (rna_id, w["window_frame_indices"]) not in completed_windows
        ]
        if not pending_wins:
            print(
                f"[skip] ({rna_idx}/{len(ordered_rnas)}) {rna_id} (L={n_tokens}): "
                f"all {len(rna_wins)} windows already completed.",
                flush=True,
            )
            continue

        session = None
        t_rna_start = time.time()
        try:
            source = discover_trajectory_source(
                rna_id, args.archive_root, manifest_record=manifest_records.get(rna_id)
            )
            needed_frames = sorted({idx for w in pending_wins for idx in w["frames"]})
            frame_bytes = source.read_frames_bytes(needed_frames)

            # Write reference PDBs for pending windows once per frame index.
            ref_dir = args.output / "references" / rna_id
            ref_dir.mkdir(parents=True, exist_ok=True)
            ref_paths: dict[int, Path] = {}
            for f_idx in needed_frames:
                time_ps = source.frames[f_idx].time_ps
                ref_path = ref_dir / f"frame_{f_idx}_{time_ps}ps.pdb"
                if not ref_path.is_file():
                    tmp_ref = ref_path.with_name(f".{ref_path.name}.tmp")
                    tmp_ref.write_bytes(frame_bytes[f_idx])
                    os.replace(tmp_ref, ref_path)
                ref_paths[f_idx] = ref_path

            # Prepare system & topology ONCE per RNA.
            first_f0_idx = pending_wins[0]["frames"][0]
            first_f0_text = frame_bytes[first_f0_idx].decode("utf-8", errors="replace")
            sequence, ccd, system, initial_first, expected_topo = prepare_system_and_initial(
                first_f0_text, n_tokens
            )
            geom = extract_topology_geometry(expected_topo)
            effective_bs = choose_batch_size(args.batch_size, n_tokens)

            print(
                f"[rna {rna_idx}/{len(ordered_rnas)}] {rna_id} (L={n_tokens}, "
                f"A={initial_first.n_atoms}, 5p_ccd={ccd}, batch_size={effective_bs}, "
                f"pending_windows={len(pending_wins)}/{len(rna_wins)}): "
                f"creating EmuSession (equilibrium)",
                flush=True,
            )
            session = EmuSession(system, model=model, mode="equilibrium")

            for win_pos, window in enumerate(pending_wins, start=1):
                win_key = window["window_frame_indices"]
                frames = window["frames"]
                times_ps = [int(source.frames[i].time_ps) for i in frames]
                if any(b <= a for a, b in zip(times_ps, times_ps[1:])):
                    raise ValueError(f"Non-increasing frame times in {rna_id} {win_key}: {times_ps}")

                f0_idx = frames[0]
                if f0_idx == first_f0_idx:
                    initial_w = initial_first
                else:
                    f0_text = frame_bytes[f0_idx].decode("utf-8", errors="replace")
                    initial_w = map_window_initial(
                        f0_text,
                        system=system,
                        expected_sequence=sequence,
                        expected_ccd=ccd,
                        expected_topology=expected_topo,
                    )

                # CRITICAL UNIT CONVERSION: MDTraj xyz is in nm -> multiply by 10.0 for Angstroms.
                f0_coords_angstrom = np.asarray(initial_w.xyz[0] * 10.0, dtype=np.float64)
                target_count = expected_window_targets[(rna_id, win_key)]
                win_tag = f"f{'_'.join(str(x) for x in frames)}"
                pred_win_dir = args.output / "predictions" / rna_id / win_tag

                # Generate all offsets for this window on GPU, write scoring PDBs, compute geometry.
                pending_sample_records: list[dict[str, Any]] = []
                baseline_jobs: dict[int, tuple[Path, Path]] = {}

                t_win_start = time.time()
                for offset in range(1, target_count + 1):
                    target_frame_idx = frames[offset]
                    offset_ps = times_ps[offset] - times_ps[0]
                    lag_ns = float(offset_ps) / 1000.0
                    ref_path = ref_paths[target_frame_idx]

                    base_cache_key = (rna_id, f0_idx, target_frame_idx)
                    if base_cache_key not in baseline_cache:
                        baseline_jobs[offset] = (ref_paths[f0_idx], ref_path)

                    prop_seed = deterministic_seed(args.seed, rna_id, win_key, offset)
                    generated, effective_bs = propagate_with_oom_fallback(
                        session,
                        initial_w,
                        n_samples=args.n_samples,
                        lag_time_ns=lag_ns,
                        batch_size=effective_bs,
                        sampler=sampler,
                        seed=prop_seed,
                        rna_id=rna_id,
                    )

                    offset_dir = pred_win_dir / f"offset_{offset}_{offset_ps}ps"
                    for s_idx in range(generated.n_frames):
                        pred_frame = generated[s_idx]
                        pred_angstrom = np.asarray(pred_frame.xyz[0] * 10.0, dtype=np.float64)
                        is_finite = bool(np.isfinite(pred_angstrom).all())
                        geom_metrics = compute_geometry_diagnostics(
                            pred_angstrom, f0_coords_angstrom, geom
                        )
                        pred_pdb = offset_dir / f"sample_{s_idx}.pdb"
                        if is_finite:
                            write_scoring_pdb(pred_frame, sequence, pred_pdb)

                        pending_sample_records.append(
                            {
                                "offset": offset,
                                "offset_ps": offset_ps,
                                "lag_ns": lag_ns,
                                "target_frame_idx": target_frame_idx,
                                "sample_idx": s_idx,
                                "is_finite": is_finite,
                                "pred_pdb": pred_pdb,
                                "ref_path": ref_path,
                                "base_cache_key": base_cache_key,
                                "geom": geom_metrics,
                            }
                        )

                # Score baselines & predictions in parallel using USalign.
                assert usalign_bin is not None
                with ThreadPoolExecutor(max_workers=args.num_usalign_workers) as pool:
                    base_futures = {
                        offset: pool.submit(run_usalign, usalign_bin, f0_p, ref_p)
                        for offset, (f0_p, ref_p) in baseline_jobs.items()
                    }
                    sample_futures = {
                        idx: (
                            pool.submit(run_usalign, usalign_bin, rec["pred_pdb"], rec["ref_path"])
                            if rec["is_finite"]
                            else None
                        )
                        for idx, rec in enumerate(pending_sample_records)
                    }

                    for offset, fut in base_futures.items():
                        target_frame_idx = frames[offset]
                        baseline_cache[(rna_id, f0_idx, target_frame_idx)] = fut.result()

                    window_rows: list[dict[str, Any]] = []
                    for idx, rec in enumerate(pending_sample_records):
                        fut = sample_futures[idx]
                        if fut is not None:
                            u = fut.result()
                        else:
                            u = {
                                "tm_prediction_normalized": float("nan"),
                                "tm_reference_normalized": float("nan"),
                                "rmsd": float("nan"),
                                "aligned_residues": -1,
                            }
                        base = baseline_cache[rec["base_cache_key"]]
                        tm_ref = float(u["tm_reference_normalized"])
                        rmsd_val = float(u["rmsd"])
                        base_tm_ref = float(base["tm_reference_normalized"])
                        base_rmsd = float(base["rmsd"])
                        g = rec["geom"]

                        window_rows.append(
                            {
                                "rna_id": rna_id,
                                "n_tokens": n_tokens,
                                "window_frame_indices": win_key,
                                "frame_offset": int(rec["offset"]),
                                "offset_ps": int(rec["offset_ps"]),
                                "lag_ns": float(rec["lag_ns"]),
                                "target_frame_index": int(rec["target_frame_idx"]),
                                "sample_idx": int(rec["sample_idx"]),
                                "tm_prediction_normalized": float(u["tm_prediction_normalized"]),
                                "tm_reference_normalized": tm_ref,
                                "rmsd": rmsd_val,
                                "aligned_residues": int(u["aligned_residues"]),
                                "baseline_tm_prediction_normalized": float(
                                    base["tm_prediction_normalized"]
                                ),
                                "baseline_tm_reference_normalized": base_tm_ref,
                                "baseline_rmsd": base_rmsd,
                                "tm_improvement": tm_ref - base_tm_ref,
                                "rmsd_reduction": base_rmsd - rmsd_val,
                                "bond_mae_vs_f0": float(g["bond_mae_vs_f0"]),
                                "o3p_max_dev_vs_f0": float(g["o3p_max_dev_vs_f0"]),
                                "clashes_per_1k_atoms": float(g["clashes_per_1k_atoms"]),
                                "severe_nonlocal_overlap_pairs": int(
                                    g["severe_nonlocal_overlap_pairs"]
                                ),
                                "severe_nonlocal_overlap_atom_fraction": float(
                                    g["severe_nonlocal_overlap_atom_fraction"]
                                ),
                                "prediction_path": str(rec["pred_pdb"]) if rec["is_finite"] else "",
                                "reference_path": str(rec["ref_path"]),
                            }
                        )

                all_rows.extend(window_rows)
                completed_windows.add((rna_id, win_key))
                write_csv_atomic(metrics_csv_path, all_rows, fieldnames=STRUCTURE_METRICS_COLUMNS)

                win_tm = _finite_mean([r["tm_reference_normalized"] for r in window_rows])
                win_base = _finite_mean([r["baseline_tm_reference_normalized"] for r in window_rows])
                win_elapsed = time.time() - t_win_start
                print(
                    f"  [{rna_id} win {win_pos}/{len(pending_wins)} {win_key}] "
                    f"mean_TM={win_tm:.4f} copy_f0={win_base:.4f} "
                    f"delta={win_tm - win_base:+.4f} bs={effective_bs} elapsed={win_elapsed:.1f}s",
                    flush=True,
                )

            save_reports()
            print(
                f"[rna done] {rna_id}: elapsed={time.time() - t_rna_start:.1f}s "
                f"(total_rows={len(all_rows)})",
                flush=True,
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            failures[rna_id] = err
            print(f"[ERROR] Failed evaluating {rna_id}: {err}", flush=True)
            save_reports()
        finally:
            if session is not None:
                del session
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not all_rows:
        raise RuntimeError(f"Evaluation produced zero rows; failures={failures}")

    write_csv_atomic(metrics_csv_path, all_rows, fieldnames=STRUCTURE_METRICS_COLUMNS)
    save_reports()

    summary_path = args.output / "summary.json"
    print(f"[done] Evaluation complete in {time.time() - t_eval_start:.1f}s.", flush=True)
    print(f"  structure_metrics.csv: {metrics_csv_path}", flush=True)
    print(f"  per_rna.csv:           {args.output / 'per_rna.csv'}", flush=True)
    print(f"  summary.json:          {summary_path}", flush=True)
    print(f"  evaluation_report.md:  {args.output / 'evaluation_report.md'}", flush=True)
    if failures:
        print(f"  failures ({len(failures)}): {failures}", flush=True)


if __name__ == "__main__":
    main()
