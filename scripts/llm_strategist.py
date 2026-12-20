"""Can a language model make markets? An LLM as the quant, Mercury as the market.

A local open-weights model (via Ollama, nothing leaves the machine) gets what a
human quant would get before writing a market maker for Mercury: the rules of
the game, the objective, and the measured market facts from the calibration
(fill probability and markout at each quote distance, how much the mid moves
every 3 seconds). It answers with two formulas, bid and ask distance from the
mid in ticks as functions of inventory q and time t, in the same formula
language as the Mercury terminal's strategy editor. They are compiled with the
terminal's own parser (scripts/grid.mjs) into a `grid` quote policy.

Each run then iterates like a quant would: the strategy trades the six
training days, the model sees its score (and the score of the textbook
formula on the same days, as a benchmark) and revises, for ROUNDS rounds. The
run's best strategy on the training days is then tested on the six held-out
days used everywhere else, paired against the learned network and the
formula. RUNS independent runs (different sampling seeds) measure how much the
answer depends on the luck of one conversation. Every prompt and reply is
saved, so the study can be audited and the formulas replayed in Mercury.

    MERCURY_BUILD=~/mercury/build python scripts/llm_strategist.py [model]
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapt import TEST, TRAIN, load_bridge, score  # noqa: E402
from mmlab.evaluate import paired  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OLLAMA = "http://127.0.0.1:11434/api/chat"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5:7b"
RUNS, ROUNDS, RETRIES = 8, 5, 2
QMAX = 20

LANGUAGE = """Formula language (same as Mercury's strategy editor): numbers, q, t, + - * / % ** ( ),
comparisons and `cond ? a : b`, and the functions abs min max sqrt exp log pow floor ceil round sign tanh clamp(x, lo, hi).
Each formula is at most 200 characters."""


def facts(bridge) -> str:
    cal = bridge["calibration"]
    rows = "\n".join(
        f"  {r['depth']:>3} ticks | {100 * r['p']:5.1f}% | {r['adverse']:+.2f} ticks" for r in cal["rows"]
    )
    p = bridge["model_params"]
    ts = bridge["tick_scale"]
    return f"""You are writing the quoting rule of a market maker that will trade inside Mercury, a simulated stock exchange
(a price-time priority limit order book with simulated traders: other market makers, arbitrageurs, institutions, retail).

How your market maker trades:
- Every 3 seconds it cancels its quotes and posts one bid and one ask, each for one clip of 50 shares,
  at a distance from the current mid price that YOU choose, in ticks (1 tick = $0.01). Distance 0 means at the mid.
- Its inventory q is counted in clips: q = +3 means it is long 150 shares. It can hold at most {QMAX} clips either way.
- Episodes are 10 minutes (200 quotes); t goes from 0 at the start to 1 at the end of each episode.
  A trading day is 6.5 hours, i.e. 39 back-to-back episodes, and inventory carries over between episodes.

How it is scored, per episode:
  score = PnL - {p['running_penalty']:.4f} * (time-average of q^2 over the episode) - {p['terminal_penalty']:.4f} * (q_end^2 - q_start^2)
  PnL is marked to the mid and measured in units of {ts:.2f} ticks on one 50-share clip.
  So inventory is penalised: holding 10 clips for a whole episode costs {p['running_penalty'] * 100:.1f} points.

What we measured in this market (a fixed-distance probe quoting for two full days):
  quote distance | chance the quote is filled within a 3 s window | mid move over the next 3 s against the maker after a fill
{rows}
  The mid moves by about {cal['sd_mid_per_window_ticks']:.1f} ticks (standard deviation) every 3 seconds.

{LANGUAGE}

You answer with two formulas giving the distance from the mid in ticks, as functions of q (inventory in clips, -{QMAX}..{QMAX})
and t (0..1 through the episode): "bid" for the buy quote and "ask" for the sell quote. Distances are clamped at 0
(the mid) and 500 ticks. A larger bid distance makes you less likely to buy; a larger ask distance makes you less
likely to sell. Think about the trade-off between earning the spread, getting filled, and the inventory penalty.

Reply as JSON: {{"reasoning": "<a few sentences>", "bid": "<formula>", "ask": "<formula>"}}"""


def chat(messages, seed):
    body = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "format": {
            "type": "object",
            "properties": {"reasoning": {"type": "string"}, "bid": {"type": "string"}, "ask": {"type": "string"}},
            "required": ["reasoning", "bid", "ask"],
        },
        "options": {"seed": seed, "temperature": 0.7, "num_ctx": 8192},
    }
    req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())["message"]["content"]


def compile_grid(bid, ask, tick_scale):
    out = subprocess.run(
        ["node", str(ROOT / "scripts" / "grid.mjs")],
        input=json.dumps({"bid": bid, "ask": ask, "qmax": QMAX, "tickScale": tick_scale}),
        capture_output=True, text=True, check=True,
    )
    return json.loads(out.stdout)


def summarise(rows):
    x = rows[:, 0]
    return {
        "objective": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x))),
        "pnl": float(rows[:, 1].mean()), "clips_filled": float(rows[:, 3].mean()),
        "abs_q_mean": float(rows[:, 4].mean()), "carry_pnl": float(rows[:, 5].mean()),
        "edge_pnl": float((rows[:, 1] - rows[:, 5]).mean()),
    }


def feedback(s, ref):
    return f"""Result of that strategy on the six training days (234 episodes):
  score {s['objective']:.2f} per episode (standard error {s['se']:.2f})
  PnL {s['pnl']:.2f}, of which {s['edge_pnl']:.2f} from the spread you earned on fills and {s['carry_pnl']:.2f} from price moves on the inventory you held
  {s['clips_filled']:.0f} clips filled per episode, average |q| {s['abs_q_mean']:.2f} clips
For reference, the textbook model-based market maker (Cartea-Jaimungal) scores {ref:.2f} on the same days.
Revise the formulas to improve the score. Reply in the same JSON format."""


def main():
    t0 = time.time()
    bridge, p = load_bridge()
    ts = bridge["tick_scale"]
    system = facts(bridge)
    tmp = Path(tempfile.mkdtemp(prefix="llm-"))
    out_dir = ROOT / "results" / "llm"
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_files = [ROOT / "results" / "mercury" / n for n in ("rl.policy", "cj.policy")]
    ref_train = score(ref_files, ts, p, TRAIN)
    cj_train = float(ref_train["cj"][:, 0].mean())
    print("cj on train", round(cj_train, 2), flush=True)

    runs = [{"seed": k, "messages": [{"role": "system", "content": system},
                                     {"role": "user", "content": "Write your first strategy."}], "rounds": []}
            for k in range(RUNS)]
    for rnd in range(ROUNDS):
        files = {}
        for run in runs:
            for attempt in range(RETRIES + 1):
                reply = chat(run["messages"], seed=1000 * run["seed"] + 10 * rnd + attempt)
                run["messages"].append({"role": "assistant", "content": reply})
                try:
                    ans = json.loads(reply)
                    g = compile_grid(str(ans["bid"]), str(ans["ask"]), ts)
                except (ValueError, KeyError, TypeError) as e:
                    g = {"error": f"reply is not valid JSON with bid and ask: {e}"}
                if "error" not in g:
                    break
                run["messages"].append({"role": "user", "content": f"That did not compile: {g['error']}. {LANGUAGE} Reply in the same JSON format."})
            if "error" in g:
                run["rounds"].append({"round": rnd, "error": g["error"]})
                run["messages"].append({"role": "user", "content": "Write a strategy that compiles."})
                continue
            f = tmp / f"llm-r{run['seed']}-k{rnd}.policy"
            f.write_text(g["text"].replace("name your-mm", f"name llm-r{run['seed']}-k{rnd}"))
            files[run["seed"]] = f
            run["rounds"].append({"round": rnd, "bid": ans["bid"], "ask": ans["ask"],
                                  "reasoning": ans.get("reasoning", ""), "preview": g["preview"],
                                  "clamped": [g["low"], g["high"]], "policy": f.name})
        if files:
            res = score(list(files.values()), ts, p, TRAIN)
        for run in runs:
            r = run["rounds"][-1]
            if "error" in r:
                continue
            r["train"] = summarise(res[Path(r["policy"]).stem])
            print(f"run {run['seed']} round {rnd}: {r['train']['objective']:.2f}  bid={r['bid']!r} ask={r['ask']!r}", flush=True)
            if rnd < ROUNDS - 1:
                run["messages"].append({"role": "user", "content": feedback(r["train"], cj_train)})

    # Each run's best strategy on the training days, and its first one (zero-shot), on the held-out days.
    finals = []
    for run in runs:
        ok = [r for r in run["rounds"] if "train" in r]
        if not ok:
            continue
        best = max(ok, key=lambda r: r["train"]["objective"])
        run["best_round"], run["first_round"] = best["round"], ok[0]["round"]
        for tag, r in (("best", best), ("first", ok[0])):
            dst = out_dir / f"run{run['seed']}-{tag}.policy"
            dst.write_text((tmp / r["policy"]).read_text().replace(Path(r["policy"]).stem, f"llm-run{run['seed']}-{tag}"))
            finals.append(dst)
    test = score(ref_files + finals, ts, p, TEST)
    obj = {k: v[:, 0] for k, v in test.items()}
    best_keys = [k for k in obj if k.endswith("-best")]
    first_keys = [k for k in obj if k.endswith("-first")]
    pooled_best = np.mean([obj[k] for k in best_keys], axis=0)  # an LLM run picked at random, episode by episode
    pooled_first = np.mean([obj[k] for k in first_keys], axis=0)
    for run in runs:
        if "best_round" in run:
            run["test_best"] = summarise(test[f"run{run['seed']}-best"])
            run["test_first"] = summarise(test[f"run{run['seed']}-first"])
            run["best_vs_cj"] = paired(obj[f"run{run['seed']}-best"], obj["cj"])
    out = {
        "model": MODEL, "runs_n": RUNS, "rounds_n": ROUNDS, "train_seeds": TRAIN, "test_seeds": TEST,
        "cj_train": cj_train,
        "test": {"rl": summarise(test["rl"]), "cj": summarise(test["cj"])},
        "llm_best_mean": {"objective": float(pooled_best.mean()), "se": float(pooled_best.std(ddof=1) / np.sqrt(len(pooled_best)))},
        "llm_first_mean": {"objective": float(pooled_first.mean()), "se": float(pooled_first.std(ddof=1) / np.sqrt(len(pooled_first)))},
        "paired_test": {
            "llm_best_vs_cj": paired(pooled_best, obj["cj"]),
            "llm_best_vs_rl": paired(pooled_best, obj["rl"]),
            "llm_first_vs_cj": paired(pooled_first, obj["cj"]),
            "llm_best_vs_first": paired(pooled_best, pooled_first),
        },
        "runs": [{k: v for k, v in r.items() if k != "messages"} for r in runs],
        "seconds": round(time.time() - t0),
    }
    (ROOT / "results" / "llm.json").write_text(json.dumps(out, indent=1, default=float))
    for run in runs:
        (out_dir / f"run{run['seed']}-transcript.json").write_text(json.dumps(run["messages"], indent=1))
    print(json.dumps({k: out[k] for k in ("test", "llm_best_mean", "llm_first_mean", "paired_test")}, indent=1))


if __name__ == "__main__":
    main()
