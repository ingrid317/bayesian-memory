# Personalized lexical memory prototype

The memory file stores a single controlled user, `test_user`. Under that key,
each source expression maps to its intended targets. Each target edge records
its directional pair, count, and the full observations keyed by observation
ID. Those keys double as the processed IDs. An eligible ID already present
anywhere in this user's graph is skipped, even if a later record assigns it to
another pair.

The updater trusts the boolean eligibility flag in the observation file. A
score measures the number of distinct eligible observations of a pair. The
source score sums its outgoing edge scores at retrieval time. Retrieval uses
exact, case-sensitive matching and ranks by descending score, with alphabetical
target order for ties. Run one updater at a time for a given memory file.

The three local WildFeedback observations from the `sat_dsat_annotation`
configuration, `train` split, are negative controls. The separate four-row
synthetic fixture supplies three distinct eligible IDs and one repeated ID.
Expected scores are 2 for `discuss → negotiate`, 1 for `discuss → debate`,
and 3 for `discuss` overall. This checks counting and retrieval with known
inputs. Evaluation of intent interpretation and real user histories remains
open. The tests use local files and make zero LLM calls.

From the project root in WSL, run:

```bash
python3 -B -m unittest discover -s tests -v
python3 memory.py --memory memory.json update conversation_analysis/phrase_pair_observations.json
python3 memory.py --memory memory.json update tests/fixtures/synthetic_phrase_pair_observations.json
python3 memory.py --memory memory.json retrieve discuss
```

Use `py` in place of `python3` in Windows PowerShell. Use a fresh path for
`memory.json` to reproduce the expected update counts of 0 and 3.
