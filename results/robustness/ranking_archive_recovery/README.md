# Original Ranking Data Recovery

The original ranking files were recovered locally on 2026-11-03 from the
user-provided `mlws1` archive:

`ranking-originals-20261103T001428Z.tar.gz`

SHA-256:
`f82480f88ff972683506a31ba4b4364b5ac516004e11b6edfe5fb97215d44280`

Only missing `example_dirs` files are restored. Existing summaries, run
metadata, and quality metrics are not replaced. Their parsed JSON content
agrees with the archive; byte differences are line-ending differences.

## Verification Scope

- Nine runs: seven LLaDA runs with T=2,4,8,16,32,64,128 and the two LLaMA
  runs `llama8b-n100` and `llama8b-n100-t2.0`.
- Each has 543 example directories and 1,639 candidate JSONL files.
- All JSONL candidate rows are parsed strictly and checked for required
  fields and finite non-null numeric values. Null scores remain intact.
- Candidate counts and all four candidate score means agree with the
  last summary record for each original item, within 1e-8 tolerance.
- The first three archived matched-N=10 replicates per run are reproduced
  using the existing analysis code and seeds 42, 43, and 44. This is a
  spot-check, not a rerun of all 1,000 replicates or every filter setting.
- Every copied file is checked against its staged SHA-256 hash. The
  manifest gives per-run inventory hashes, counts, and comparison results.

The diffusion candidate files contain the final K=256 scores. They do not
provide individual scores for every K merely because summaries for all K
are present.

## Historical Directory Layout

The 580 side-specific summary records reduce to 543 original item IDs;
the directories use original item IDs rather than separate side IDs.
The recovered pools agree with the **last** summary record for each ID.
They are not a complete reconstruction of both sides' individual pools.

Item `92025` also retains `y2.jsonl` from its earlier sentence-side record,
whereas its last record and `prompts.jsonl` contain only `y0`, `y1`, and `d`.
This extra historical file is preserved, not deleted or silently excluded.
The historical robustness loader reads all candidate files, including this
one. That behavior reproduces the checked archived subsampling replicates.
For three runs, reading all directory candidates instead of only candidates
in the final summary changes the unnormalized-clean aggregate. The primary
normalized-clean ranking aggregates agree for all nine runs.

Keep summary-based reaggregation and directory-based robustness calculations
distinct. A future correction to candidate selection would be a new
analysis and must not silently overwrite historical results.

## Distribution Status

The original archive is published in the
[ranking data release](https://github.com/nielshannemann/ambient-thesis-evaluation/releases/tag/ranking-originals-20261103).
Download the
[archive](https://github.com/nielshannemann/ambient-thesis-evaluation/releases/download/ranking-originals-20261103/ranking-originals-20261103T001428Z.tar.gz)
and its
[checksum file](https://github.com/nielshannemann/ambient-thesis-evaluation/releases/download/ranking-originals-20261103/ranking-originals-20261103T001428Z.tar.gz.sha256).
The release also supplies the manifest and restoration helper. The archive
and example directories remain outside normal Git history.

GitHub's release metadata report the original archive size and SHA-256 digest
shown above. The published manifest and helper digests also match the local
files. `publication_record.json` records the release metadata separately;
the original recovery manifest remains the unchanged pre-publication record.

If the checkout does not contain `scripts/restore_ranking_archive.py`, download
the helper from the release and place it at that path first. After obtaining
the archive, restore it from the repository root with Python 3.11 or later:

```bash
python scripts/restore_ranking_archive.py /path/to/ranking-originals-20261103T001428Z.tar.gz
```

The script uses only standard-library modules, verifies the complete archive
hash, rejects unsafe members, and checks all destination conflicts before
copying any missing files. It never replaces summaries or metadata. Add
`--check` to verify that all original example files are already restored
without writing. The script does not change the historical directory layout
or candidate-selection behavior described above.

No new model generation or model scoring was performed. Historical
item-level LLM-judge decisions and missing guided/quote coverage evaluation
outputs are independent archival issues and are not restored by this bundle.
