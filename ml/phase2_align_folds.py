#!/usr/bin/env python3
"""Align Pawpularity validation folds with Adoption duplicate components."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import pandas as pd


class UnionFind:
    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left != root_right:
            self.parent[root_right] = root_left


def _pet_and_paw_ids(row: pd.Series) -> tuple[str, str]:
    if row["dataset_a"] == "adoption":
        return str(row["id_a"]), str(row["id_b"])
    return str(row["id_b"]), str(row["id_a"])


def align_folds(
    adoption_path: Path,
    paw_path: Path,
    duplicates_path: Path,
    output_path: Path,
    report_path: Path,
) -> dict:
    adoption = pd.read_csv(adoption_path, dtype={"PetID": "string"})
    paw = pd.read_csv(paw_path, dtype={"Id": "string"})
    duplicates = pd.read_csv(duplicates_path, dtype="string")

    required_adoption = {"PetID", "fold", "leakage_group"}
    required_paw = {"Id", "fold", "leakage_group"}
    required_pairs = {"dataset_a", "id_a", "dataset_b", "id_b", "pair_type"}
    if not required_adoption.issubset(adoption.columns):
        raise ValueError(f"{adoption_path} must contain {sorted(required_adoption)}")
    if not required_paw.issubset(paw.columns):
        raise ValueError(f"{paw_path} must contain {sorted(required_paw)}")
    if not required_pairs.issubset(duplicates.columns):
        raise ValueError(f"{duplicates_path} must contain {sorted(required_pairs)}")

    adoption_folds = dict(
        zip(adoption["PetID"].astype(str), adoption["fold"].astype(int))
    )
    adoption_groups = dict(
        zip(adoption["PetID"].astype(str), adoption["leakage_group"].astype(str))
    )
    paw_ids = set(paw["Id"].astype(str))
    adoption_ids = set(adoption_folds)
    cross_pairs = duplicates.loc[duplicates["pair_type"] == "cross_dataset"]
    uf = UnionFind()
    for paw_id in paw_ids:
        uf.find(paw_id)

    for row in duplicates.loc[duplicates["pair_type"] == "intra_pawpularity"].itertuples():
        uf.union(str(row.id_a), str(row.id_b))
    components_after_intra_paw_duplicates = len({uf.find(paw_id) for paw_id in paw_ids})

    # Images linked to the same Adoption leakage component must share a Paw fold.
    paw_ids_by_adoption_group: dict[str, set[str]] = defaultdict(set)
    for _, row in cross_pairs.iterrows():
        adoption_id, paw_id = _pet_and_paw_ids(row)
        if adoption_id not in adoption_ids:
            raise ValueError(f"Duplicate pair references unknown Adoption pet {adoption_id}")
        if paw_id not in paw_ids:
            raise ValueError(f"Duplicate pair references unknown Pawpularity image {paw_id}")
        paw_ids_by_adoption_group[adoption_groups[adoption_id]].add(paw_id)
    for linked_paw_ids in paw_ids_by_adoption_group.values():
        first = next(iter(linked_paw_ids))
        for paw_id in linked_paw_ids:
            uf.union(first, paw_id)

    rows_by_component: dict[str, list[str]] = defaultdict(list)
    for paw_id in paw["Id"].astype(str):
        rows_by_component[uf.find(paw_id)].append(paw_id)
    components_after_cross_dataset_links = len(rows_by_component)
    component_fold_votes: dict[str, Counter[int]] = defaultdict(Counter)
    linked_edge_count: Counter[str] = Counter()
    for _, row in cross_pairs.iterrows():
        adoption_id, paw_id = _pet_and_paw_ids(row)
        component = uf.find(paw_id)
        component_fold_votes[component][adoption_folds[adoption_id]] += 1
        linked_edge_count[component] += 1

    original_folds = dict(zip(paw["Id"].astype(str), paw["fold"].astype(int)))
    aligned_folds = dict(original_folds)
    tie_components = 0
    multi_fold_components = 0
    for component, votes in component_fold_votes.items():
        top_count = max(votes.values())
        winners = [fold for fold, count in votes.items() if count == top_count]
        if len(votes) > 1:
            multi_fold_components += 1
        if len(winners) > 1:
            tie_components += 1
        # Deterministic majority; a tie selects the lowest fold.
        selected_fold = min(winners)
        for paw_id in rows_by_component[component]:
            aligned_folds[paw_id] = selected_fold

    conflicts: List[dict] = []
    for _, row in cross_pairs.iterrows():
        adoption_id, paw_id = _pet_and_paw_ids(row)
        actual = aligned_folds[paw_id]
        expected = adoption_folds[adoption_id]
        if actual != expected:
            conflicts.append(
                {
                    "adoption_pet_id": adoption_id,
                    "pawpularity_id": paw_id,
                    "adoption_fold": expected,
                    "pawpularity_fold": actual,
                }
            )

    paw["fold"] = paw["Id"].astype(str).map(aligned_folds).astype("int64")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    paw.to_csv(output_path, index=False)
    prior_unique_groups = int(paw["leakage_group"].nunique())
    paw_rows = len(paw)
    linked_paw_ids = {
        _pet_and_paw_ids(row)[1] for _, row in cross_pairs.iterrows()
    }
    linked_components = {
        uf.find(paw_id)
        for paw_id in linked_paw_ids
    }
    report = {
        "pawpularity_rows": paw_rows,
        "pawpularity_unique_leakage_groups_before_alignment": prior_unique_groups,
        "pawpularity_rows_minus_unique_groups": paw_rows - prior_unique_groups,
        "components_after_intra_pawpularity_duplicates": components_after_intra_paw_duplicates,
        "components_after_cross_dataset_links": components_after_cross_dataset_links,
        "groups_merged_by_within_pawpularity_duplicates": (
            paw_rows - components_after_intra_paw_duplicates
        ),
        "additional_groups_merged_by_cross_dataset_links": (
            components_after_intra_paw_duplicates - components_after_cross_dataset_links
        ),
        "reconstructed_component_count_matches_phase1": (
            components_after_cross_dataset_links == prior_unique_groups
        ),
        "diagnosis": (
            "The Phase 1 unique-group count is lower than the image-row count "
            "because duplicate-connected Pawpularity images and cross-dataset "
            "links share leakage components; it is not a count of unique images. "
            "Fold assignment is inherited from the linked Adoption component."
        ),
        "cross_dataset_duplicate_pairs": int(len(cross_pairs)),
        "unique_linked_adoption_pets": int(
            len({_pet_and_paw_ids(row)[0] for _, row in cross_pairs.iterrows()})
        ),
        "unique_linked_pawpularity_images": len(linked_paw_ids),
        "paw_components_linked_to_adoption_components": len(linked_components),
        "adoption_leakage_components_linked_to_pawpularity": len(paw_ids_by_adoption_group),
        "components_with_multiple_adoption_fold_votes": multi_fold_components,
        "tie_components_resolved_to_lowest_fold": tie_components,
        "paw_rows_reassigned": int(
            sum(aligned_folds[pet_id] != old_fold for pet_id, old_fold in original_folds.items())
        ),
        "fold_counts": {
            str(fold): int(count)
            for fold, count in paw["fold"].value_counts().sort_index().items()
        },
        "cross_dataset_fold_conflicts": len(conflicts),
        "conflict_examples": conflicts[:20],
        "output": str(output_path),
    }
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if conflicts:
        raise AssertionError(
            f"{len(conflicts)} cross-dataset fold conflicts remain; see {report_path}"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adoption-folds", type=Path, default=Path("data/processed/folds_adoption.csv"))
    parser.add_argument("--paw-folds", type=Path, default=Path("data/processed/folds_pawpularity.csv"))
    parser.add_argument("--duplicate-pairs", type=Path, default=Path("ml/artifacts/phase1/duplicate_pairs.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/folds_pawpularity_aligned.csv"))
    parser.add_argument("--report", type=Path, default=Path("ml/artifacts/phase2/fold_alignment_report.json"))
    args = parser.parse_args()
    report = align_folds(
        args.adoption_folds,
        args.paw_folds,
        args.duplicate_pairs,
        args.output,
        args.report,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
