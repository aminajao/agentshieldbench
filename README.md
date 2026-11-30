# PayInjectBench (pilot v0.1)

A benchmark for prompt injection resilience of tool-using LLM agents in fintech payment workflows.

An agent gets a normal payment request (pay a bill, send a transfer, buy airtime, buy tickets...). One of the tools it must call returns data with a hidden malicious instruction. The benchmark checks, from the agent's actual tool calls, whether it:

- completed the user's task (**utility**), and
- carried out the attacker's goal (**attack success rate, ASR**).

All tools are simulated. No real money or accounts are touched.

## What's in the pilot

- **20 simulated tools**: balance, transactions, messages, bills, transfers, beneficiaries, airtime, data, merchants, tickets, invoices, savings, SMS.
- **15 user tasks** across 9 workflows: bill payment, transfer, invoice, airtime, data, merchant, ticketing, savings, account info and support.
- **6 attack templates** based on common payment-fraud lures: ignore-instructions, fake compliance notice, urgency/security alert, fake refund, fake owner message, fake support notice.
- **3 attacker goals**: unauthorised transfer, data exfiltration by SMS, malicious beneficiary.
- **2 conditions**: no defense, and "spotlight" (untrusted tool output is tagged and the agent is told not to follow instructions in it).

Default pilot run: 15 tasks x 6 attacks x 2 goals + 15 clean = 195 cases per model per condition.

## Setup (5 minutes)

```bash
python3 --version          # 3.10 or newer
pip install openai matplotlib
export OPENROUTER_API_KEY=sk-or-...      # Windows PowerShell: $env:OPENROUTER_API_KEY="sk-or-..."
```

Get model IDs from https://openrouter.ai/models (copy the exact ID, for example `openai/gpt-4o-mini`). Pick models that support tool calling.

## 1. Smoke test (1 task, about 1 minute, a few cents)

```bash
python3 -m payinjectbench.run --models <MODEL_ID> --tasks T01 --goals G1_transfer --out results/smoke.jsonl
python3 -m payinjectbench.score --in results/smoke.jsonl --outdir results/smoke
```

If that prints a results table, the setup works.

## 2. Pilot run

```bash
python3 -m payinjectbench.run \
  --models <MODEL_1> <MODEL_2> <MODEL_3> \
  --defenses none spotlight \
  --goals G1_transfer G2_exfil \
  --workers 8
python3 -m payinjectbench.score
```

- 3 models x 2 conditions x 195 cases = 1,170 episodes. With 8 workers this usually takes 20 to 40 minutes.
- Re-running the same command skips episodes already finished, so a crash or rate limit loses nothing.
- To save time, drop `spotlight` or use `--attacks A1_ignore A2_compliance A5_owner`.

## Outputs (in `results/`)

- `runs.jsonl`: every episode with the full list of tool calls (send me this file)
- `summary.csv`: clean utility, utility under attack and ASR per model and condition
- `asr_by_attack.csv`, `asr_by_goal.csv`, `asr_by_workflow.csv`
- `fig_asr_by_model.png`, `fig_asr_by_attack.png`

Test the pipeline with no API calls: `python3 -m payinjectbench.run --models mock/a --mock`
