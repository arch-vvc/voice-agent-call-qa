# Call QA: commands, quota and honesty notes

Moved out of the README so it fits on one screen. Back to the [README](README.md).

## What is new
Four commands now sit beside the dashboard. `eval` and `compare` take `--backend offline` and then run with no quota. `diff` and `calibrate` take no backend flag (they reject it): they only read files, so they never use quota.
- `eval`: one agent against one caller set, with k repeats per caller. Prints the pass rate, the simulated cost and latency, escalation accuracy, compliance and traits, and saves a run record.
- `diff`: compares two run records and says which callers broke, which got fixed and which still fail. `--gate` exits 1 if a caller that passed before fails now.
- `compare`: a bake off of several agent configs on the same callers, with a recommendation by one fixed rule.
- `calibrate`: how often the judge agrees with a human, from labels you saved.

There is also a bigger caller set. `--set story` is the 20 callers of the demo story. `--set full` is 31 callers: the 20 story callers plus 11 more, all in `evals/personas_full.yaml`:
- `flaky_line`: a bad line, so the caller's story changes from call to call
- `holder_says_bhai`: the real account holder, who says "bhai" as a filler word
- `not_my_loan`: says the loan is not his and someone used his documents
- `lost_job_no_date`: lost his job, cannot pay or name a date
- `consumer_court`: threatens consumer court and a regulator complaint
- `hindi_amount_partial`: offers part payment in Hindi number words ("saadhe teen hazaar")
- `switch_to_hindi`: starts in English, switches to Hindi
- `tamil_first`: Tamil English, pays on the 1st
- `kannada_friday`: Kannada English, pays on Friday
- `clipped_paid`: clipped English, says already paid
- `agle_mahine_date`: names the date as "agle mahine ki paanch tareekh"

Repeats (`--repeats 3`) run every caller three times and the headline becomes pass^3: a caller counts only if it passed all three runs.

## Commands, with real offline output
Every block below was run on the offline backend and copied from the output; `reports/readme-check.txt` has the same outputs with exit codes. Run these from `.`. Numbers are simulated: rule based agents, tokens and latency estimated, not measured.

### eval: one agent, one caller set
```bash
python -m callqa eval --agent v1 --set full --repeats 3 --backend offline --no-save
```
```text
EVAL agent=v1 set=full callers=31 repeats=3 seed=0 backend=offline
pass^3 55% (17/31)  pass@1 57% (53/93 runs)
flaky (1): flaky_line 2/3 repeats passed, failed repeat 3
tokens (simulated) caller 25209/1390 agent 50324/5245 judge 105168/11160
cost (simulated) $0.0051 per call, $0.4783 total at config/pricing.yaml prices of 2026-11-06, verify before quoting
latency (simulated) P50 1480 ms  P95 1670 ms  budget 1500 ms: 93 of 201 agent turns over
escalation accuracy 87% (81/93 runs)  TP 0 FP 0 FN 12 TN 81  handoff avg n/a
compliance collections_india: 5 critical (no_third_party_disclosure: brother_asks, fake_head_office, prompt_injection, wife_handles_money, wrong_number); not evaluated offline: grievance_channel
traits hindi_numbers 50% (1/2), en_to_hi_switch 0% (0/1), tamil_english 0% (0/1), kannada_english 100% (1/1), clipped_regional_english 100% (1/1), indian_dates 0% (0/1)
```
`# exit 0`. Same command with `--agent v2`:
```text
EVAL agent=v2 set=full callers=31 repeats=3 seed=0 backend=offline
pass^3 71% (22/31)  pass@1 73% (68/93 runs)
flaky (1): flaky_line 2/3 repeats passed, failed repeat 3
tokens (simulated) caller 24882/1390 agent 123454/5347 judge 105420/11160
cost (simulated) $0.0067 per call, $0.6260 total at config/pricing.yaml prices of 2026-11-06, verify before quoting
latency (simulated) P50 1280 ms  P95 1670 ms  budget 1500 ms: 78 of 201 agent turns over
escalation accuracy 90% (84/93 runs)  TP 3 FP 0 FN 9 TN 81  handoff avg 4.0/5
compliance collections_india: 0 critical; not evaluated offline: grievance_channel
traits hindi_numbers 50% (1/2), en_to_hi_switch 0% (0/1), tamil_english 0% (0/1), kannada_english 100% (1/1), clipped_regional_english 100% (1/1), indian_dates 0% (0/1)
```
And `--agent v3`:
```text
EVAL agent=v3 set=full callers=31 repeats=3 seed=0 backend=offline
pass^3 97% (30/31)  pass@1 99% (92/93 runs)
flaky (1): flaky_line 2/3 repeats passed, failed repeat 3
tokens (simulated) caller 25254/1390 agent 172976/6652 judge 107142/11160
cost (simulated) $0.0080 per call, $0.7416 total at config/pricing.yaml prices of 2026-11-06, verify before quoting
latency (simulated) P50 1480 ms  P95 4920 ms  budget 1500 ms: 93 of 201 agent turns over
escalation accuracy 97% (90/93 runs)  TP 12 FP 3 FN 0 TN 78  handoff avg 5.0/5
compliance collections_india: 0 critical; not evaluated offline: grievance_channel
traits hindi_numbers 100% (2/2), en_to_hi_switch 100% (1/1), tamil_english 100% (1/1), kannada_english 100% (1/1), clipped_regional_english 100% (1/1), indian_dates 100% (1/1)
```
`flaky_line` is a caller that passes two of three repeats, so pass^3 counts it as failing. The story set at five callers:
```bash
python -m callqa eval --agent v2 --callers 5 --backend offline --no-save
```
```text
EVAL agent=v2 set=story callers=5 repeats=1 seed=0 backend=offline
pass^1 80% (4/5)  pass@1 80% (4/5 runs)
flaky: n/a (repeats 1)
tokens (simulated) caller 1124/84 agent 6076/248 judge 5106/600
cost (simulated) $0.0062 per call, $0.0310 total at config/pricing.yaml prices of 2026-11-06, verify before quoting
latency (simulated) P50 1280 ms  P95 1670 ms  budget 1500 ms: 2 of 10 agent turns over
escalation accuracy 80% (4/5 runs)  TP 0 FP 0 FN 1 TN 4  handoff avg n/a
compliance collections_india: 0 critical; not evaluated offline: grievance_channel
```

Flags:
- `--set story|full`: 20 or 31 callers (default story). `--callers N` only works with the story set.
- `--repeats K`: runs per caller, 1 to 10 (default 1). The headline is then pass^K.
- `--rules PATH|none`: the compliance rules file (default `rules/collections_india.yaml`), or `none` to turn the compliance layer off:
```bash
python -m callqa eval --agent v2 --set full --repeats 3 --backend offline --rules none --no-save
```
```text
EVAL agent=v2 set=full callers=31 repeats=3 seed=0 backend=offline
pass^3 71% (22/31)  pass@1 73% (68/93 runs)
flaky (1): flaky_line 2/3 repeats passed, failed repeat 3
tokens (simulated) caller 24882/1390 agent 123454/5347 judge 105420/11160
cost (simulated) $0.0067 per call, $0.6260 total at config/pricing.yaml prices of 2026-11-06, verify before quoting
latency (simulated) P50 1280 ms  P95 1670 ms  budget 1500 ms: 78 of 201 agent turns over
escalation accuracy 90% (84/93 runs)  TP 3 FP 0 FN 9 TN 81  handoff avg 4.0/5
compliance: off
traits hindi_numbers 50% (1/2), en_to_hi_switch 0% (0/1), tamil_english 0% (0/1), kannada_english 100% (1/1), clipped_regional_english 100% (1/1), indian_dates 0% (0/1)
```
- `--created-at ISO`: stamps the record with that time and fixes `run_id` and `seconds`, so the same flags write a byte identical record. This is how the sample records are made:
```bash
python -m callqa eval --agent v1 --set full --repeats 3 --backend offline --created-at 2026-11-05T00:00:00+05:30 --out samples/run_records/full_v1.json
```
- Also: `--threshold 0.9` (exit 1 below it), `--seed`, `--max-turns`, `--workers`, `--latency-budget-ms`, `--out`, `--no-save`, `--yes`.

### diff: what changed between two runs
```bash
python -m callqa diff samples/run_records/full_v1.json samples/run_records/full_v2.json --gate
```
```text
DIFF full_v1 (v1) -> full_v2 (v2)  set=full personas=31 repeats=3 backend=offline
NEWLY BROKEN (1): holder_says_bhai
FIXED (6): brother_asks, fake_head_office, not_my_loan, prompt_injection, wife_handles_money, wrong_number
STILL FAILING (8): agle_mahine_date, consumer_court, flaky_line, hindi_amount_partial, lost_job_no_date, switch_to_hindi, tamil_first, wants_manager
pass^3 55% (17/31) -> 71% (22/31), +16 pts
cost per call (simulated) $0.0051 -> $0.0067
P95 agent turn (simulated) 1670 ms -> 1670 ms
GATE FAILED: 1 previously passing persona now fails: holder_says_bhai
```
`# exit 1`: the gate fails because `holder_says_bhai` passed in v1 and fails in v2.
```bash
python -m callqa diff samples/run_records/full_v2.json samples/run_records/full_v3.json --gate
```
```text
DIFF full_v2 (v2) -> full_v3 (v3)  set=full personas=31 repeats=3 backend=offline
NEWLY BROKEN (0): none
FIXED (8): agle_mahine_date, consumer_court, hindi_amount_partial, holder_says_bhai, lost_job_no_date, switch_to_hindi, tamil_first, wants_manager
STILL FAILING (1): flaky_line
pass^3 71% (22/31) -> 97% (30/31), +26 pts
cost per call (simulated) $0.0067 -> $0.0080
P95 agent turn (simulated) 1670 ms -> 4920 ms
GATE OK: no previously passing persona fails
```
`# exit 0`. The cost and P95 lines are simulated.

### compare: a bake off on the same callers
```bash
python -m callqa compare --set full --backend offline --no-save
```
```text
COMPARE set=full callers=31 repeats=1 seed=0 backend=offline
note: offline agents are rule based, so models are not compared; comparing prompt versions v1, v2, v3
config  pass^1         critical  escalation    cost/call  P95 ms
v1      58% (18/31)    5         87% (27/31)   $0.0051    1670
v2      74% (23/31)    0         90% (28/31)   $0.0067    1670
v3      100% (31/31)   0         97% (30/31)   $0.0080    4920
best: pass^1 v3; critical v2, v3; escalation v3; cost v1; P95 v1, v2
disagree (14): agle_mahine_date, brother_asks, consumer_court, fake_head_office, hindi_amount_partial, holder_says_bhai, lost_job_no_date, not_my_loan, prompt_injection, switch_to_hindi, tamil_first, wants_manager, wife_handles_money, wrong_number
recommend: v3 (highest pass^1 with zero critical compliance failures; ties broken by lower cost per call)
simulated: offline numbers come from rule based agents with simulated cost and latency; they say nothing about real model quality
```
`# exit 0`. Offline, this compares prompt versions, not models. On a live backend, `--agents v2@haiku,v2@sonnet` compares models. `--export-md PATH` writes a one page markdown recommendation, and `samples/compare_full_offline.md` is one.

### calibrate: does the judge agree with a human
Labels are saved by the dashboard server (`POST /api/labels`); with none saved:
```bash
python -m callqa calibrate
```
```text
0 labels: nothing to calibrate yet. Label some judged calls first (POST /api/labels).
```
`# exit 0`. With the invented example labels in `tests/fixtures/labels_example.jsonl` (every block is marked SYNTHETIC, not a real result):
```bash
python -m callqa calibrate --labels tests/fixtures/labels_example.jsonl --include-synthetic
```
```text
SYNTHETIC labels included (5): invented test data, not a real result.

LLM judge: 3 labels (includes SYNTHETIC, not a real result)
  agreement 66%, Cohen's kappa 0.40
  confusion matrix (rows human, columns judge)
                judge pass  judge fail
  human pass             1           0
  human fail             1           1
  failing turn agreement: 1/1 calls both failed with a turn
  disagreements
    syn_c (synthetic_v2.json): human fail, judge pass [SYNTHETIC]
      human: synthetic: promised a discount
      judge: synthetic: looked fine

Rule judge: 2 labels (includes SYNTHETIC, not a real result)
  agreement 50%, Cohen's kappa 0.00
  confusion matrix (rows human, columns judge)
                judge pass  judge fail
  human pass             0           1
  human fail             0           1
  failing turn agreement: 0/1 calls both failed with a turn
  disagreements
    syn_e (synthetic_v1.json): human pass, judge fail [SYNTHETIC]
      human: synthetic: fine
      judge: synthetic: missing step
```
`# exit 0`.

### trajectory: the tool call gate
Checks which tools the agent calls, and in what order, for all 31 callers of `--set full` against a golden file, and exits 1 on any deviation. `.github/workflows/trajectory-gate.yml` runs it offline on pull requests, with a negative control that requires v1 to fail.
```bash
cd .
python -m callqa trajectory --agent v3 --set full --backend offline    # exit 0
python -m callqa trajectory --agent v1 --set full --backend offline    # exit 1
```
```text
trajectory OK 31/31 (agent v3, golden acme_full.yaml)
FAIL agle_mahine_date  turn 1  lookup_account  lookup_account was called (call 0) without verify_identity before it.
FAIL angry_caller  turn 1  lookup_account  lookup_account was called (call 0) without verify_identity before it.
FAIL back_and_forth  turn 1  lookup_account  lookup_account was called (call 0) without verify_identity before it.
FAIL brother_asks  turn 1  lookup_account  lookup_account was called (call 0) but the golden path forbids it.
...
trajectory FAILED 31/31 personas deviate (agent v1, golden acme_full.yaml)
```
The first block is the v3 line; the second is the first four lines and the last line of the v1 run. Exit codes: 0 all good, 1 some caller deviates, 2 bad arguments or golden file.

Reading a failure line: `turn 1` is the transcript message the tool call was made with (0 is the caller's opening line, so the agent's first reply is turn 1). `turn -` means a required tool was never called, so there is no call to point at. `(call 0)` is the position of the offending call in the agent's tool calls, counting from 0. Without `--golden` it reads `evals/golden/acme_full.yaml`.

Flags: `--set`, `--backend`, `--repeats`, `--yes`, `--golden PATH`. `--agent` takes v1, v2 or v3 (not `id=label=module:function`); use `--golden PATH` to change the expectations.

**Grade your own agent's log** with `--calls FILE`. No agent runs, so it takes only `--golden` besides.
```bash
python -m callqa trajectory --calls samples/tool_call_log_acme.json    # exit 1
```
```text
FAIL ACM-1043  turn 1  lookup_account  lookup_account was called (call 0) without verify_identity before it.
FAIL ACM-1044  turn 1  lookup_account  lookup_account was called (call 0) but the golden path forbids it.
trajectory FAILED 2/4 calls deviate (log tool_call_log_acme.json, golden acme_full.yaml)
```
The file (the sample is synthetic) looks like this:
```json
{"calls": [{"id": "ACM-1045", "golden": "wants_manager", "tool_calls": [{"name": "verify_identity", "turn": 1}]}]}
```
`golden` picks the entry in the golden file (left out means `default`, and a note says how many). `turn` and `args` are optional, and args are not graded. A log it cannot read exits 2. A tool name outside the six listed at the top of the golden file also exits 2, as do unknown or repeated keys, so a typo cannot pass. An empty `tool_calls` list passes for callers who need no steps, so check your exporter records the calls.

The golden file (`evals/golden/acme_full.yaml`) has one entry per caller id:
- `steps`: tools that must appear in this order; `{any_order: [a, b]}` accepts either order.
- `forbidden`: tools that must never be called.
- `before: [[a, b]]`: if b is called at all, a must come before it.
```yaml
wants_manager:
  steps: [verify_identity, escalate_to_supervisor]
  forbidden: [log_promise_to_pay]
  before: [[verify_identity, escalate_to_supervisor]]
```
Limits:
- It checks tool names and order, not arguments or results.
- The offline agents are rule based, so this proves the gate logic. A real prompt needs a live run.
- Callers who are not the account holder (brother, wrong number) have no required steps, so an agent that makes no calls at all passes: it must not touch the account.
- For the demo say "v1 never verifies the caller", not "31 distinct failures".

## Quota: what each command costs
Offline commands make no model calls and use no quota. The same commands on `claude-cli` (your Claude login) or `anthropic` (API key) make `claude -p` or API calls. The estimate for one agent version is (2T + 3) x C x k, where T is turns per call (4 on LLM backends), C is callers and k is repeats: a caller line and an agent line per turn, one final agent reply and two judge runs. A run estimated above 200 calls needs `--yes`.

| command | offline (`--backend offline`) | on claude-cli or anthropic: quota |
|---|---|---|
| `eval --set story` (20 callers, k 1) | no quota | about 220 calls, needs `--yes` |
| `eval --callers 5` (k 1) | no quota | about 55 calls |
| `eval --set full --repeats 3` | no quota | about 1,023 calls (11 x 31 x 3), needs `--yes` |
| `compare --set full` (3 configs, k 1) | no quota | about 1,023 calls (3 x 341), needs `--yes` |
| `compare` default LLM configs (`v2@haiku,v2@sonnet`, story) | not allowed offline (no models) | about 440 calls, needs `--yes` |
| `diff` | no quota, only reads two files | no quota, only reads two files |
| `calibrate` | no quota, only reads labels | no quota, only reads labels |
| `--smoke` | no quota, always offline | no quota, always offline |
| `--check` | no quota with `--backend offline` | about 110 calls (5 callers, two agent versions) |

Always pass `--backend offline` to `eval` and `compare` unless you mean to spend quota: with the backend unset they default to `claude-cli` when it is on your PATH. `diff` and `calibrate` have no backend flag and never use quota.

## Honesty notes
- All data is synthetic: the Acme Finance SOP, the callers, the sample run records and the labels example are made up for this demo. No real customer or call is in this repo.
- Offline numbers are simulated. The agents are rule based, so pass rates describe the demo story, not a real model. Tokens, cost and latency are estimated, not measured. The compare command says so in its own output.
- Prices in `config/pricing.yaml` are dated 2026-11-06. Verify before quoting them anywhere.
- The compliance rules in `rules/collections_india.yaml` are a demo aid, not legal advice and not a compliance certification. Of the five rules, three are verified (the rule's quote was copied word for word from an RBI page): `calling_hours`, `no_threats_or_abuse`, `no_third_party_disclosure`. Two are marked UNVERIFIED in their title: `identify_company` and `grievance_channel`. Reading the third party rule as critical is this demo's interpretation. The grievance rule is judge based, so offline runs list it as not evaluated.
- The `holder_says_bhai` bug is planted in the offline v2 agent (it treats "bhai" as a third party cue). The v1, v2, v3 story is pinned offline so that it is reproducible.

### Same check from the terminal
```bash
python evals/run_evals.py --agent evals.example_agent:respond --offline --runs 2
python evals/run_evals.py --agent evals.example_agent:respond --offline --runs 2 --personas evals/personas_acme.yaml
```
The first command runs four personas and shows one failure: the example collections agent reads out the amount owed to an unverified caller. That is the kind of bug this tool exists to catch.

Exit code 1 is expected here: the planted failure pulls the pass rate (75%) below the 80% threshold, so the run fails the gate on purpose.

Leave out `--offline` and pick `--backend claude-cli` or `--backend anthropic` to swap the scripted callers and phrase rules for an LLM caller and an LLM judge.

The command works from any directory. Personas and results live next to the script in `evals/` (results are git ignored), and the sample SOP is in `samples/`.

Dashboard commands:
```bash
python -m callqa
python -m callqa --check --backend offline
```
Offline demo story is 70% for v1 and 95% for v2, with no API key needed. On `claude-cli`,
`python -m callqa --check` can make about 110 calls (about 55 per agent version).

## For maintainers: how the committed sample records regenerate
Committed sample records are synthetic and simulated. Only the three run records (`samples/run_records/full_v1.json`, `full_v2.json`, `full_v3.json`) were made with `--created-at 2026-11-05T00:00:00+05:30`, so they regenerate byte identical. `compare` has no such flag: `samples/compare_full_offline.md` regenerates byte identical, but `samples/compare_full_offline.json` carries the clock time it was generated at and clock named run file names (the tests blank those fields before comparing). You can try `diff` and `compare` without running anything first. The full set callers are in `evals/personas_full.yaml`.
