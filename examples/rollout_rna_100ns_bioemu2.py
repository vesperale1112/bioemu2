#!/usr/bin/env python3
"""Long-trajectory (100 ns) iterative RNA rollout using BioEmu2 propagation.

Produces standardized trajectory outputs compatible with the unified CPU
long-trajectory evaluator:
  - <output>/trajectories/<rna_id>/topology.pdb
  - <output>/trajectories/<rna_id>/traj_<rep>.npz
  - <output>/rollout_manifest.json

Each propagation step uses ``lag_time_ns=1.0`` (1 ns) for ``num_steps_traj=100``
steps -> 101 frames at 0, 1, 2, ..., 100 ns (times_ps = 0, 1000, ..., 100000).
An ``EmuSession`` is created once per RNA so trunk embeddings are computed once
and reused across all independent replicate trajectories and rollout steps.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import time
import zipfile
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

import biotite.structure as bs
import mdtraj as md
import numpy as np
import torch
from biotite.structure.io.pdb import PDBFile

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

DEFAULT_RNA_IDS: list[str] = [
    "4ZNP_1_A_decoys",
    "6UFM_1_B_decoys",
    "8UO6_1_B_decoys",
    "8QO2_1_A_decoys",
    "9CBX_1_N_decoys",
]

SMOKE_RNA_IDS: list[str] = ["4ZNP_1_A_decoys"]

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

    def read_frame_text(self, frame_index: int) -> str:
        entry = self.frames[frame_index]
        if self.kind == "zip":
            with zipfile.ZipFile(self.path, "r") as zf:
                return zf.read(entry.member_name).decode("utf-8", errors="replace")
        return (self.path / entry.member_name).read_text(encoding="utf-8", errors="replace")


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


def _verify_strictly_increasing_times(rna_id: str, times_ps: list[int], source: Path) -> None:
    for prev, curr in zip(times_ps, times_ps[1:]):
        if curr <= prev:
            raise ValueError(
                f"Non-strictly-increasing timestamps in {rna_id} ({source}): "
                f"{prev} ps followed by {curr} ps"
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
    """Parse a GROMACS 5'-OH RNA PDB into a clean heavy-atom Biotite AtomArray.

    Handles:
    - Stripping hydrogens, waters, and ions.
    - Single-chain validation and normalization to chain ``A``.
    - GROMACS phosphate oxygen renaming (``O1P -> OP1``, ``O2P -> OP2``).
    - Insertion-code safe sequential residue renumbering ``1..N`` and clearing
      ``ins_code`` (required for structures such as ``7VNV_1_A_decoys``).
    - Replacing residue 0 with its unphosphorylated 5'-OH nucleoside CCD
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

    # Compute residue boundaries BEFORE clearing ins_code so insertion-code
    # residues (e.g., 17 and 17a in 7VNV_1_A_decoys) remain distinct.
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


def prepare_initial(
    pdb_text: str,
    expected_tokens: int | None = None,
) -> tuple[str, str, System, md.Trajectory]:
    atoms, sequence, ccd = clean_gromacs_rna_atoms(pdb_text)
    if expected_tokens is not None and len(sequence) != expected_tokens:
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
    return sequence, ccd, system, initial


def write_canonical_topology_pdb(frame: md.Trajectory, sequence: str, output: Path) -> None:
    """Write canonical heavy-atom RNA topology PDB (residue 0 restored to A/C/G/U)."""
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


def extract_atom_metadata(topology: md.Topology, sequence: str) -> dict[str, np.ndarray]:
    atoms = list(topology.atoms)
    atom_names = np.array([str(a.name).strip() for a in atoms], dtype=str)
    res_ids = np.array([int(a.residue.index) + 1 for a in atoms], dtype=np.int32)
    res_names = np.array(
        [
            sequence[0] if a.residue.index == 0 else str(a.residue.name).strip()
            for a in atoms
        ],
        dtype=str,
    )
    chain_ids = np.array(
        [str(a.residue.chain.chain_id or "A") for a in atoms],
        dtype=str,
    )
    elements = np.array(
        [
            str(a.element.symbol).strip().upper() if a.element is not None else ""
            for a in atoms
        ],
        dtype=str,
    )
    coord_mask = np.ones(len(atoms), dtype=bool)
    return {
        "atom_names": atom_names,
        "res_ids": res_ids,
        "res_names": res_names,
        "chain_ids": chain_ids,
        "elements": elements,
        "coord_mask": coord_mask,
    }


def save_trajectory_npz_atomic(
    path: Path,
    *,
    coords_angstrom: np.ndarray,
    times_ps: np.ndarray,
    atom_meta: dict[str, np.ndarray],
    diverged: bool,
    diverged_frame: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Temp filename must end in .npz so NumPy does not silently append .npz.
    tmp_path = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(
        tmp_path,
        coords=np.asarray(coords_angstrom, dtype=np.float32),
        times_ps=np.asarray(times_ps, dtype=np.float32),
        atom_names=atom_meta["atom_names"],
        res_ids=atom_meta["res_ids"],
        res_names=atom_meta["res_names"],
        chain_ids=atom_meta["chain_ids"],
        elements=atom_meta["elements"],
        coord_mask=atom_meta["coord_mask"],
        diverged=np.bool_(diverged),
        diverged_frame=np.int32(diverged_frame),
    )
    os.replace(tmp_path, path)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def inspect_existing_npz(path: Path, expected_atoms: int) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        with np.load(path) as data:
            coords = data["coords"]
            times_ps = data["times_ps"]
            if coords.ndim != 3 or coords.shape[1] != expected_atoms or coords.shape[2] != 3:
                return None
            if len(times_ps) != coords.shape[0] or coords.shape[0] < 1:
                return None
            diverged = bool(data["diverged"].item()) if "diverged" in data else False
            diverged_frame = int(data["diverged_frame"].item()) if "diverged_frame" in data else -1
            return {
                "n_frames": int(coords.shape[0]),
                "times_ps_start": float(times_ps[0]),
                "times_ps_end": float(times_ps[-1]),
                "diverged": diverged,
                "diverged_frame": diverged_frame,
            }
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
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
        "--output",
        type=Path,
        required=True,
        help="Output directory for trajectories/ and rollout_manifest.json.",
    )
    parser.add_argument(
        "--rna-ids",
        type=str,
        nargs="+",
        default=None,
        help="RNA IDs to roll out (space or comma separated). Defaults to 5 representative val RNAs.",
    )
    parser.add_argument(
        "--n-trajectories",
        type=int,
        default=3,
        help="Number of independent replicate trajectories per RNA (default: 3).",
    )
    parser.add_argument(
        "--lag-time-ns",
        type=float,
        default=1.0,
        help="Lag time in nanoseconds per propagation step (default: 1.0).",
    )
    parser.add_argument(
        "--num-steps-traj",
        type=int,
        default=100,
        help="Number of propagation steps per trajectory (default: 100 -> 101 frames at 0..100 ns).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="Number of EDM diffusion steps per propagation call (default: 50).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Base deterministic seed (default: 2026).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run and overwrite existing traj_<rep>.npz files.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Quick smoke test: 1 RNA (4ZNP_1_A_decoys), 1 trajectory, 3 steps (4 frames), 10 diffusion steps.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Validate archive loading and initial RNA preparation on CPU without running GPU rollout.",
    )
    args = parser.parse_args()

    rna_ids = parse_rna_ids(args.rna_ids)
    if args.smoke:
        if not rna_ids:
            rna_ids = list(SMOKE_RNA_IDS)
        args.n_trajectories = 1
        args.num_steps_traj = 3
        args.steps = 10
    elif not rna_ids:
        rna_ids = list(DEFAULT_RNA_IDS)

    if args.n_trajectories < 1 or args.num_steps_traj < 1 or args.steps < 1:
        parser.error("--n-trajectories, --num-steps-traj, and --steps must be >= 1")
    if not math.isfinite(args.lag_time_ns) or args.lag_time_ns <= 0.0:
        parser.error("--lag-time-ns must be finite and positive")
    if not args.prepare_only and args.checkpoint is None:
        parser.error("--checkpoint is required unless --prepare-only is set")

    args.output.mkdir(parents=True, exist_ok=True)
    step_ps = float(args.lag_time_ns) * 1000.0
    target_ns = float(args.num_steps_traj) * float(args.lag_time_ns)

    manifest_records: dict[str, dict[str, Any]] = {}
    if args.manifest is not None and args.manifest.is_file():
        manifest_records = read_manifest_records(args.manifest, set(rna_ids))

    manifest_path = args.output / "rollout_manifest.json"
    trajectories_entries: list[dict[str, Any]] = []
    failures: dict[str, str] = {}

    def flush_manifest() -> None:
        payload = {
            "schema_version": 1,
            "model": "bioemu2",
            "checkpoint": str(args.checkpoint) if args.checkpoint is not None else None,
            "n_trajectories": int(args.n_trajectories),
            "target_ns": float(target_ns),
            "step_ps": float(step_ps),
            "lag_time_ns": float(args.lag_time_ns),
            "n_steps_diffusion": int(args.steps),
            "seed": int(args.seed),
            "smoke": bool(args.smoke),
            "rna_ids": list(rna_ids),
            "trajectories": trajectories_entries,
            "failures": failures,
        }
        write_json_atomic(manifest_path, payload)

    # Prepare all RNAs upfront on CPU to fail fast on bad inputs while still being fault-tolerant.
    prepared: list[tuple[str, str, str, System, md.Trajectory, dict[str, np.ndarray]]] = []
    for rna_id in rna_ids:
        try:
            source = discover_trajectory_source(
                rna_id,
                args.archive_root,
                manifest_record=manifest_records.get(rna_id),
            )
            frame0_text = source.read_frame_text(0)
            sequence, ccd, system, initial = prepare_initial(frame0_text)
            atom_meta = extract_atom_metadata(initial.topology, sequence)

            rna_out_dir = args.output / "trajectories" / rna_id
            topo_pdb = rna_out_dir / "topology.pdb"
            write_canonical_topology_pdb(initial, sequence, topo_pdb)

            prepared.append((rna_id, sequence, ccd, system, initial, atom_meta))
            print(
                f"[prepare] {rna_id}: n_tokens={len(sequence)} n_atoms={initial.n_atoms} "
                f"5p_ccd={ccd} source={source.kind}:{source.path.name} "
                f"frame0_time_ps={source.frames[0].time_ps}",
                flush=True,
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            failures[rna_id] = err
            print(f"[ERROR] Failed to prepare {rna_id}: {err}", flush=True)
            flush_manifest()

    flush_manifest()
    if args.prepare_only:
        print(
            f"[prepare-only] Prepared {len(prepared)}/{len(rna_ids)} RNAs cleanly. "
            f"Manifest written to {manifest_path}",
            flush=True,
        )
        return

    if not prepared:
        raise RuntimeError(f"No RNAs could be prepared; failures={failures}")

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for BioEmu2 rollout.")

    print(
        f"[init] Loading BioEmu2 checkpoint={args.checkpoint} "
        f"gpu={torch.cuda.get_device_name(0)} "
        f"rnas={len(prepared)} n_traj={args.n_trajectories} "
        f"steps_traj={args.num_steps_traj} lag_ns={args.lag_time_ns} "
        f"diffusion_steps={args.steps}",
        flush=True,
    )
    model = load_model(checkpoint_path=args.checkpoint, device="cuda")
    if not model.supports_propagation:
        raise RuntimeError(f"Checkpoint does not support propagation: {args.checkpoint}")
    sampler = EDMSampler(num_steps=args.steps)

    t_global_start = time.time()
    for rna_idx, (rna_id, sequence, ccd, system, initial, atom_meta) in enumerate(prepared, start=1):
        rna_out_dir = args.output / "trajectories" / rna_id
        topo_rel = f"trajectories/{rna_id}/topology.pdb"
        n_tokens = len(sequence)
        n_atoms = int(initial.n_atoms)

        # Check which replicates already exist so we avoid recomputing embeddings if all are done.
        pending_reps: list[int] = []
        for rep in range(args.n_trajectories):
            npz_path = rna_out_dir / f"traj_{rep}.npz"
            existing = None if args.overwrite else inspect_existing_npz(npz_path, n_atoms)
            if existing is not None:
                print(
                    f"[skip] {rna_id} rep={rep}: existing {npz_path.name} "
                    f"(frames={existing['n_frames']}, diverged={existing['diverged']})",
                    flush=True,
                )
                trajectories_entries.append(
                    {
                        "rna_id": rna_id,
                        "rep": rep,
                        "n_tokens": n_tokens,
                        "n_atoms": n_atoms,
                        "n_frames": existing["n_frames"],
                        "target_frames": args.num_steps_traj + 1,
                        "times_ps_start": existing["times_ps_start"],
                        "times_ps_end": existing["times_ps_end"],
                        "diverged": existing["diverged"],
                        "diverged_frame": existing["diverged_frame"],
                        "npz_path": f"trajectories/{rna_id}/traj_{rep}.npz",
                        "topology_pdb": topo_rel,
                        "resumed": True,
                    }
                )
                flush_manifest()
            else:
                pending_reps.append(rep)

        if not pending_reps:
            continue

        session = None
        try:
            print(
                f"[rna {rna_idx}/{len(prepared)}] {rna_id} (L={n_tokens}, A={n_atoms}): "
                f"creating EmuSession (equilibrium) for reps={pending_reps}",
                flush=True,
            )
            session = EmuSession(system, model=model, mode="equilibrium")
            # Frame 0 coordinates converted explicitly from nm (MDTraj) to Angstroms.
            f0_angstrom = np.asarray(initial.xyz[0] * 10.0, dtype=np.float32)

            for rep in pending_reps:
                npz_path = rna_out_dir / f"traj_{rep}.npz"
                coords_buf = np.empty((args.num_steps_traj + 1, n_atoms, 3), dtype=np.float32)
                times_buf = np.empty((args.num_steps_traj + 1,), dtype=np.float32)
                coords_buf[0] = f0_angstrom
                times_buf[0] = np.float32(0.0)

                curr = initial[0]
                valid_frames = 1
                diverged = False
                diverged_frame = -1
                t_rep_start = time.time()
                log_interval = 1 if args.num_steps_traj <= 10 else 10

                for step in range(1, args.num_steps_traj + 1):
                    step_seed = deterministic_seed(args.seed, rna_id, rep, step)
                    try:
                        nxt = session.propagate(
                            curr,
                            lag_time_ns=args.lag_time_ns,
                            batch_size=1,
                            sampler=sampler,
                            seed=step_seed,
                            progress=False,
                        )
                    except torch.linalg.LinAlgError as exc:
                        print(
                            f"[WARN] {rna_id} rep={rep} step={step}: alignment LinAlgError "
                            f"({exc}); marking trajectory diverged.",
                            flush=True,
                        )
                        diverged = True
                        diverged_frame = step
                        break

                    if not np.isfinite(nxt.xyz).all():
                        print(
                            f"[WARN] {rna_id} rep={rep} step={step}: non-finite coordinates "
                            f"detected; stopping trajectory and saving {valid_frames} valid frames.",
                            flush=True,
                        )
                        diverged = True
                        diverged_frame = step
                        break

                    # CRITICAL: MDTraj stores xyz in nanometers -> multiply by 10.0 for Angstroms.
                    coords_buf[step] = np.asarray(nxt.xyz[0] * 10.0, dtype=np.float32)
                    times_buf[step] = np.float32(step * step_ps)
                    valid_frames = step + 1
                    curr = nxt

                    if step % log_interval == 0 or step == args.num_steps_traj:
                        elapsed = time.time() - t_rep_start
                        sec_per_step = elapsed / step
                        eta = sec_per_step * (args.num_steps_traj - step)
                        print(
                            f"  [{rna_id} rep={rep}] step {step}/{args.num_steps_traj} "
                            f"({step * args.lag_time_ns:.1f}/{target_ns:.1f} ns) "
                            f"elapsed={elapsed:.1f}s ({sec_per_step:.2f}s/step) eta={eta:.1f}s",
                            flush=True,
                        )

                save_trajectory_npz_atomic(
                    npz_path,
                    coords_angstrom=coords_buf[:valid_frames],
                    times_ps=times_buf[:valid_frames],
                    atom_meta=atom_meta,
                    diverged=diverged,
                    diverged_frame=diverged_frame,
                )
                rep_elapsed = time.time() - t_rep_start
                trajectories_entries.append(
                    {
                        "rna_id": rna_id,
                        "rep": rep,
                        "n_tokens": n_tokens,
                        "n_atoms": n_atoms,
                        "n_frames": valid_frames,
                        "target_frames": args.num_steps_traj + 1,
                        "times_ps_start": float(times_buf[0]),
                        "times_ps_end": float(times_buf[valid_frames - 1]),
                        "diverged": diverged,
                        "diverged_frame": diverged_frame,
                        "npz_path": f"trajectories/{rna_id}/traj_{rep}.npz",
                        "topology_pdb": topo_rel,
                        "elapsed_seconds": round(rep_elapsed, 2),
                        "resumed": False,
                    }
                )
                flush_manifest()
                print(
                    f"[saved] {rna_id} rep={rep}: frames={valid_frames}/{args.num_steps_traj + 1} "
                    f"diverged={diverged} elapsed={rep_elapsed:.1f}s -> {npz_path}",
                    flush=True,
                )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            failures[rna_id] = err
            print(f"[ERROR] Rollout failed for {rna_id}: {err}", flush=True)
            flush_manifest()
        finally:
            if session is not None:
                del session
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    total_elapsed = time.time() - t_global_start
    print(
        f"[done] Completed {len(trajectories_entries)} trajectories across "
        f"{len(prepared)} prepared RNAs (failures={len(failures)}) in {total_elapsed:.1f}s. "
        f"Manifest: {manifest_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
