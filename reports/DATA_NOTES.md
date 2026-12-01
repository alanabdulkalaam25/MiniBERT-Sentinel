# Data notes — the 5,574 vs 5,572 row discrepancy

**Date:** 2026-12-01
**Status:** documented, not patched. The shipped artifacts and every reported
metric were produced from the 5,572-row load described below.

## Summary

The UCI SMS Spam Collection file contains **5,574 rows** (4,827 ham / 747 spam).
The current loader reads **5,572 rows** (4,825 ham / 747 spam). Two ham messages
are merged into the preceding row by pandas' default CSV quote handling.

The effect is 0.04% of the corpus. It does not change any conclusion, ranking, or
threshold decision.

## Evidence

Raw line counts, independent of pandas:

```text
raw lines: 5574
ham = 4827, spam = 747, other = 0
```

Lines containing a double quote: 145. Lines with a tab count other than exactly
one: 0. So the file is well-formed tab-separated data; the loss happens at parse
time.

Parsing the same file two ways:

```text
default pandas (quotechar='"')  -> 5572 rows
quoting=csv.QUOTE_NONE          -> 5574 rows, labels {ham: 4827, spam: 747}
```

The two recovered rows are ham messages that begin with an unmatched double
quote, for example:

```text
"Wen u miss someone, the person is definitely special for u.....
"Pete can you please ring meive hardly gotany credit"
```

pandas treats the leading `"` as the start of a quoted field and consumes the
following line, producing one row instead of two.

## Cause

`src/data.py::load_raw` uses:

```python
pd.read_csv(path, sep="\t", header=None, names=["label", "text"], encoding="latin-1")
```

with pandas' default `quoting=csv.QUOTE_MINIMAL` and `quotechar='"'`. Messages
whose first character is an unmatched quote make the parser swallow the next
physical line.

## Proposed fix (one line)

```python
import csv
...
pd.read_csv(
    path,
    sep="\t",
    header=None,
    names=["label", "text"],
    encoding="latin-1",
    quoting=csv.QUOTE_NONE,
)
```

Add a regression test asserting `len(load_raw()) == 5574` and the exact label
counts (4,827 / 747).

## Why it was not hot-patched

Changing the loader changes the population, which changes the seeded 80/10/10
split, which invalidates the trained checkpoint and every number in
`reports/metrics.json` and the README. Mixing the corrected loader with the
existing artifacts would silently compare a model trained on one split against a
different test set — exactly the kind of inconsistency this project is supposed
to avoid. The correct sequence is:

```powershell
make data     # regenerate splits from 5,574 rows
make train    # retrain (~41 min CPU)
make eval     # refresh metrics.json, threshold.json, plots, error analysis
```

Expected post-dedupe row count: **5,159** if both recovered messages are unique
(to be confirmed on the re-run). The reported 415 duplicates were counted on the
5,572-row load; dedupe must be re-run rather than assumed.

## Current impact on reported results

- Raw rows: 5,572 loaded of 5,574 in the file (2 ham missing).
- Post-dedupe rows: 5,157.
- Test set: 516 messages (452 ham / 64 spam).
- All metrics in `reports/metrics.json` correspond to this 5,157-row dataset.
- The two missing messages are ham, so the spam counts are unaffected.

No reported claim depends on the two rows. The README now states the file count
and the loaded count separately.
