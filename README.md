# Bayesian prompt optimization for a multi-hop retrieval agent

This repository applies MIPROv2 (Opsahl-Ong et al., EMNLP 2024) to a ReAct agent that retrieves evidence for multi-hop claims.
MIPROv2 does not change model weights. It searches over the instructions and few-shot demonstrations of each module in the program, and it uses Bayesian optimization (Optuna TPE) to choose which combination to try next.

The setup follows the DSPy tutorial [Building RAG as Agent](https://dspy.ai/tutorials/agents/), with three changes: the retriever is a local BM25 index, the task model is Llama-3.1-8B-Instruct, and the corpus is a small HoVer subset with distractors.

## Result

Top-5 recall of gold Wikipedia titles on 100 held-out 3-hop HoVer claims. The task model is the same in both ReAct rows.

| Agent | R@5 |
|---|---|
| BM25 on the raw claim, no LLM | 0.567 |
| ReAct, original prompt | 0.627 |
| ReAct, MIPROv2-optimized prompt | **0.720** |

Paired comparison of the two ReAct rows on the same 100 claims:

| Quantity | Value |
|---|---|
| Mean difference in R@5 | +0.093 |
| 95% CI (paired bootstrap, 10,000 resamples) | [+0.023, +0.163] |

The gain is positive, but with 100 claims its size is uncertain.

## What changed in the agent's behaviour

| Per claim, mean over 100 dev claims | Original | Optimized |
|---|---|---|
| Titles in the final answer | 27.6 | 3.6 |
| Claims that return more than 5 titles | 66 | 10 |
| ReAct steps | 13.7 | 12.3 |
| Claims that use all 20 steps | 56 | 51 |
| Input tokens | 64,700 | 138,600 |
| LLM calls | 14.7 | 13.9 |

The original agent lists most of the titles it saw during search. The metric scores only the first five, so gold titles are often pushed out.
The optimized agent returns a short list. Its search behaviour is close to the original: the number of steps barely changes, and half of the claims still run to the step limit.
The gain therefore comes mostly from the final answer, not from better search.

The optimized prompt costs about 2.1 times more input tokens per claim, because the demonstrations are resent at every ReAct step.

## What the optimizer searched over

The agent has two LLM modules. Each has two variables, so one configuration is four choices out of 3 × 6 × 3 × 6 = 324.

| Variable | Options | Selected |
|---|---|---|
| Search module: instruction | 3 (original + 2 proposed) | original |
| Search module: demo set | 6 | 3 single-step demos |
| Extraction module: instruction | 3 (original + 2 proposed) | proposed instruction 1 |
| Extraction module: demo set | 6 | 3 full trajectories with answers |

Everything else is fixed: the model, the two tools, the ReAct loop (at most 20 steps), and the metric.

The next configuration is chosen by TPE. TPE models p(x | y), not p(y | x): it does not predict the score y of a configuration x. Instead it splits the past trials into a good group and a bad group by score, and estimates how often each configuration appears in each group, l(x) for the good group and g(x) for the bad group. It then samples candidates from l(x) and runs the one with the highest ratio l(x) / g(x).

Scores of the full evaluations during the search (80 validation claims from the training split):

| Trial | Configuration | R@5 |
|---|---|---|
| 1 | original prompt | 0.621 |
| 7 | best minibatch average so far | 0.688 |
| 13 | best minibatch average so far | 0.650 |
| 19 | best minibatch average so far (selected) | 0.738 |

Minibatch scores (35 claims) ranged from 0.53 to 0.77. Some configurations scored below the original prompt.

The selected configuration is in `outputs/optimized_react_light_llama-3.1-8b_20261130_181708.json`.

## Relation to reinforcement learning

The project has two levels.

- Inner level: the ReAct agent searches step by step, reads the results, and decides the next step. This has a state and a sequence of actions, so it has the form of a reinforcement learning episode. But the agent does not learn here. It only follows the prompt.
- Outer level: MIPROv2 chooses the prompt. This level learns, but in a bandit style. It treats one whole inner episode as a single black-box score.

So the learning happens at the outer level, and the outer level has no state.

The outer level also differs from a plain bandit. A plain bandit algorithm such as UCB treats the 324 combinations as 324 unrelated options, and each one has to be tried separately. TPE uses the structure of the space. If (demo set B, instruction X) scores high, it infers that (demo set B, instruction Z) may also be good, because the two share B. This is why 25 trials can find a reasonable configuration among 324 combinations.

## Setup

| Item | Value |
|---|---|
| Task | HoVer, 3-hop claims: given a claim, return the Wikipedia titles needed to verify it |
| Corpus | 12,362 Wikipedia abstracts: gold documents plus 10 TF-IDF distractors per evaluated claim |
| Splits | 352 claims, one per HotpotQA id: 100 train / 100 dev / 152 test (test is unused) |
| Retriever | BM25 (`rank_bm25`) over title + abstract |
| Tools | `search_wikipedia` (top-5 passages + titles of ranks 6–30), `lookup_wikipedia` (by title) |
| Task model | Llama-3.1-8B-Instruct served with vLLM, temperature 0, 32,768-token context |
| Teacher and instruction proposer | qwen-plus, temperature 0.7 |
| Optimizer | `dspy.MIPROv2(auto="light")`, 3 bootstrapped demos per module, 0 labeled demos |
| Search | 25 trials, minibatch of 35, full evaluation on 80 claims about every 5 trials |
| Metric | Top-5 recall of gold titles; during bootstrapping only trajectories with recall 1.0 are kept |
| Software | DSPy 3.0.4, Optuna TPE sampler with `multivariate=True` |

## Cost

| Stage | Model | Calls | Input tokens |
|---|---|---|---|
| Baseline evaluation, 100 claims | Llama-3.1-8B | 1,472 | 6.5M |
| Optimization | Llama-3.1-8B | more than 10,000 | more than 45.5M |
| Optimization | qwen-plus | 195 | 0.24M |
| Optimized evaluation, 100 claims | Llama-3.1-8B | 1,393 | 13.9M |

The optimization counter for Llama is capped at 10,000 calls, so the true numbers are higher.
The optimization took about 2.5 hours on one L40S GPU.

## Limitations

- This is one optimization run with one seed, evaluated on 100 claims.
- The optimizer's selection is noisy. It ranks configurations on minibatches of 35 claims and on at most 80 validation claims. In a post-hoc ablation on the same 100 dev claims, the selected demonstrations with the original instructions score 0.763, and the full selected configuration scores 0.720 (difference −0.043, 95% CI [−0.077, −0.013]). The selected instructions alone score 0.617, against 0.627 for the original prompt. So the gain comes from the demonstrations, and the optimizer kept a proposed instruction that lowers the score. The ablation was run on dev after the main result, so 0.763 is not a clean estimate.
- There is no comparison with a simpler optimizer. The ablation suggests that bootstrapped demonstrations without any Bayesian search could give a similar gain, but this was not tested. The result therefore does not show that the Bayesian search itself helps.
- The search is limited to the candidates it is given: 2 proposed instructions and 6 demo sets per module. It cannot change the tools, the step limit, or the program structure.
- The corpus has 12,362 passages. The baseline is much higher than in the DSPy tutorial (0.08), which searches all 2017 Wikipedia abstracts, so the room for improvement is smaller and the numbers do not transfer to open-domain retrieval.

## Files

| File | Purpose |
|---|---|
| `prepare_data.py` | Builds `data/corpus.json` and `data/splits.json` from a HoVer file |
| `agent.py` | BM25 tools, metric, model setup, ReAct program |
| `run_eval.py` | Evaluates the original or a saved optimized agent and stores full trajectories |
| `optimize.py` | Runs MIPROv2 and saves the optimized program |
| `run_chain.sh` | Baseline evaluation, optimization, optimized evaluation |
| `serve_vllm.sbatch` | Slurm job that serves the task model with vLLM |

The data is not included. `prepare_data.py` expects a JSON list of HoVer claims in MuSiQue-style format: each item has `question` (the claim), `paragraphs` (with `title`, `paragraph_text`, `is_supporting`), `_hover_hop`, and `_hpqa_id`. The first 1,000 items must carry the distractor paragraphs.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python prepare_data.py /path/to/hover_with_distractors.json

# Serve the task model (any OpenAI-compatible endpoint works)
export VLLM_KEY=$(openssl rand -hex 16)
sbatch --export=ALL,VLLM_KEY,MODEL_DIR=/path/to/Llama-3.1-8B-Instruct,PYTHON=/path/to/env/bin/python serve_vllm.sbatch

export VLLM_BASE_URL=http://127.0.0.1:8765/v1   # e.g. through an SSH tunnel
export VLLM_API_KEY=$VLLM_KEY
export DASHSCOPE_API_KEY=...                    # for the qwen-plus teacher and proposer
./run_chain.sh
```

## References

- Opsahl-Ong et al. Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs. EMNLP 2024.
- Khattab et al. DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines. ICLR 2024.
- Jiang et al. HoVer: A Dataset for Many-Hop Fact Extraction And Claim Verification. Findings of EMNLP 2020.
- Bergstra et al. Algorithms for Hyper-Parameter Optimization. NeurIPS 2011 (TPE).
