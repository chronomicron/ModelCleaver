#!/usr/bin/env python3
"""Standalone, standard-library benchmark prototype for generated task probes, local
scoring, and paired summaries. The run command calls an OpenAI-compatible HTTP chat
endpoint and writes JSON results; code-task scoring executes model-provided Python
in a subprocess with a timeout, which is not a security sandbox and must not be used
for untrusted model output. Demo mode uses scripted mock responses and no model
service.
Entry point: `main()` for the standalone `demo`, `run`, and `compare` CLI commands.
Version history: see Git history for this file."""
from __future__ import annotations
import argparse, json, math, random, re, subprocess, sys, time, urllib.request
from dataclasses import dataclass, field
from typing import Callable

SUITE_VERSION = "cb-0.1"

# ---------------- ground truth (exact big-int math) ----------------
def pi_digits(n):
    scale = 10 ** (n + 10)
    def atan_inv(x):
        total = term = scale // x
        k, sign, x2 = 1, -1, x * x
        while term:
            term //= x2; k += 2
            total += sign * (term // k); sign = -sign
        return total
    return str(4 * (4 * atan_inv(5) - atan_inv(239)))[1:n + 1]

def e_digits(n):
    scale, total, term, k = 10 ** (n + 10), 0, 10 ** (n + 10), 0
    while term:
        total += term; k += 1; term //= k
    return str(total)[1:n + 1]

def sqrt2_digits(n):
    return str(math.isqrt(2 * 10 ** (2 * (n + 5))))[1:n + 1]

# ---------------- data model ----------------
@dataclass
class Item:
    id: str; family: str; level: int; max_level: int
    messages: list                      # initial chat messages
    check: Callable[[str], float]       # score in [0,1] from final text
    turns: list = field(default_factory=list)   # extra user turns (multi-turn)
    agent: dict | None = None           # {"env": fn(name,args)->str, "max_steps": n}
    script: list = field(default_factory=list)  # oracle replies (mock models only)
    max_tokens: int = 400

@dataclass
class Reply:
    text: str; ctoks: int = 0; secs: float = 0.0; tg: float | None = None; pp: float | None = None

def nums(text):
    return re.findall(r"-?\d+", text.replace(",", ""))

# ---------------- generators ----------------
def g_arith(rng, level, i):
    a, b = (rng.randint(10 ** (level - 1), 10 ** level - 1) for _ in range(2))
    gold = str(a * b)
    return Item(f"arith{level}-{i}", "arithmetic", level, 12,
        [{"role": "user", "content": f"Compute {a} * {b}. Output only the integer."}],
        lambda t, g=gold: float(nums(t)[-1:] == [g]), script=[gold], max_tokens=300)

def g_const(rng, level, i):
    name, fn = rng.choice([("pi", pi_digits), ("e", e_digits), ("the square root of 2", sqrt2_digits)])
    gold = fn(level)
    def chk(t, g=gold):
        got = re.sub(r"\D", "", t.split(".", 1)[1] if "." in t else t)
        n = 0
        while n < len(g) and n < len(got) and got[n] == g[n]: n += 1
        return n / len(g)           # graded: correct-prefix fraction
    return Item(f"const{level}-{i}", "recall_digits", level, 100,
        [{"role": "user", "content": f"Give the first {level} digits of {name} after the decimal point. Output only the digits."}],
        chk, script=[gold], max_tokens=400)

def g_chain(rng, level, i):
    v = rng.randint(3, 20); start = v; steps = []
    for _ in range(level):
        op = rng.choice(["add", "sub", "mul"])
        if op == "add": k = rng.randint(2, 15); v += k; steps.append(f"adds {k}")
        elif op == "sub" and v > 15: k = rng.randint(2, 12); v -= k; steps.append(f"removes {k}")
        else: k = rng.choice([2, 3]); v *= k; steps.append(f"multiplies the total by {k}")
    story = f"A box starts with {start} marbles. " + " ".join(f"Then Sam {s}." for s in steps)
    gold = str(v)
    return Item(f"chain{level}-{i}", "multistep_math", level, 8,
        [{"role": "user", "content": story + " How many marbles are in the box now? Output only the number."}],
        lambda t, g=gold: float(nums(t)[-1:] == [g]), script=[gold])

def g_vars(rng, level, i):
    vals = {"v1": rng.randint(1, 9)}; lines = [f"v1 = {vals['v1']}"]
    for n in range(2, level + 1):
        p = f"v{rng.randint(1, n - 1)}"; k = rng.randint(1, 9); op = rng.choice("+-*")
        vals[f"v{n}"] = eval(f"{vals[p]}{op}{k}"); lines.append(f"v{n} = {p} {op} {k}")
    gold = str(vals[f"v{level}"])
    return Item(f"vars{level}-{i}", "state_tracking", level, 12,
        [{"role": "user", "content": "\n".join(lines) + f"\nWhat is the value of v{level}? Output only the integer."}],
        lambda t, g=gold: float(nums(t)[-1:] == [g]), script=[gold])

NOUNS = "river lamp harbor ledger orchard compass violin glacier market tunnel".split()
def g_needle(rng, level, i):
    code = str(rng.randint(10000, 99999)); vault = rng.randint(100, 999)
    def sent(): return f"The {rng.choice(NOUNS)} number {rng.randint(1, 9999)} was inspected on day {rng.randint(1, 365)}."
    body = []
    while sum(map(len, body)) < level * 4: body.append(sent())
    pos = rng.randint(0, len(body))
    body.insert(pos, f"The access code for vault {vault} is {code}.")
    body.insert(rng.randint(0, len(body)), f"The access code for vault {vault + 1} is {rng.randint(10000, 99999)}.")
    return Item(f"needle{level}-{i}", "long_context", level, 8000,
        [{"role": "user", "content": " ".join(body) + f"\n\nWhat is the access code for vault {vault}? Output only the code."}],
        lambda t, g=code: float(g in t), script=[code], max_tokens=200)

def g_json(rng, level, i):
    nm, age, city = rng.choice(["Ana", "Bo", "Cy", "Dee"]), rng.randint(20, 80), rng.choice(["Lyon", "Oslo", "Quito", "Perth"])
    def chk(t, nm=nm, age=age, city=city):
        m = re.search(r"\{.*\}", t, re.S)
        try: d = json.loads(m.group(0))
        except Exception: return 0.0
        return (str(d.get("name")) == nm) / 3 + (str(d.get("age")) == str(age)) / 3 + (str(d.get("city")) == city) / 3
    gold = json.dumps({"name": nm, "age": age, "city": city})
    return Item(f"json-{i}", "format_json", 1, 1,
        [{"role": "user", "content": f"{nm} is {age} years old and lives in {city}. Reply with only a JSON object with keys name, age (integer), city."}],
        chk, script=[gold], max_tokens=200)

CODE_TASKS = [
    ("sum_even", "takes a list of ints and returns the sum of the even ones", lambda xs: sum(x for x in xs if x % 2 == 0), lambda r: [r.randint(-20, 20) for _ in range(r.randint(0, 8))]),
    ("count_vowels", "takes a string and returns how many vowels (aeiou, any case) it contains", lambda s: sum(c in "aeiouAEIOU" for c in s), lambda r: "".join(r.choice("abcEIOu xyz") for _ in range(r.randint(0, 12)))),
    ("second_largest", "takes a list of ints and returns the second largest distinct value, or None if there is none", lambda xs: (sorted(set(xs))[-2] if len(set(xs)) > 1 else None), lambda r: [r.randint(-5, 5) for _ in range(r.randint(0, 6))]),
    ("rle", "run-length encodes a string, e.g. 'aab' -> 'a2b1'", lambda s: "".join(f"{c}{len(list(g))}" for c, g in __import__('itertools').groupby(s)), lambda r: "".join(r.choice("aab") for _ in range(r.randint(0, 10)))),
]
def run_code(code, fname, cases):
    prog = code + f"\n\nimport json,sys\n_c=json.loads(sys.stdin.read())\n_ok=0\nfor a,e in _c:\n    try:\n        _ok+= {fname}(a)==e\n    except Exception: pass\nprint(_ok)\n"
    try:
        p = subprocess.run([sys.executable, "-I", "-c", prog], input=json.dumps(cases), capture_output=True, text=True, timeout=10)
        return int(p.stdout.strip().splitlines()[-1]) / len(cases)
    except Exception:
        return 0.0
def g_code(rng, level, i):
    name, spec, ref, gen = CODE_TASKS[(i + level) % len(CODE_TASKS)]
    cases = []
    for _ in range(8):
        a = gen(rng); cases.append([a, ref(a)])
    def chk(t, name=name, cases=cases):
        m = re.search(r"```(?:python)?\n(.*?)```", t, re.S)
        return run_code(m.group(1) if m else t, name, cases)
    gold = {"sum_even": "def sum_even(xs):\n    return sum(x for x in xs if x % 2 == 0)",
            "count_vowels": "def count_vowels(s):\n    return sum(c in 'aeiouAEIOU' for c in s)",
            "second_largest": "def second_largest(xs):\n    s = sorted(set(xs))\n    return s[-2] if len(s) > 1 else None",
            "rle": "def rle(s):\n    import itertools\n    return ''.join(f'{c}{len(list(g))}' for c, g in itertools.groupby(s))"}[name]
    return Item(f"code-{name}-{i}", "code_tests", 1, 1,
        [{"role": "user", "content": f"Write a Python function `{name}` that {spec}. Return only code."}],
        chk, script=[gold], max_tokens=600)

def g_dialog(rng, level, i):
    code, cat = str(rng.randint(1000, 9999)), rng.choice(["Miso", "Pip", "Nori"])
    turns = [f"What is {rng.randint(2, 50)} + {rng.randint(2, 50)}? Output only the number." for _ in range(level)]
    turns.append("What was my locker code? Output only the code.")
    first = f"For later: my locker code is {code} and my cat is named {cat}. Reply only 'OK'."
    return Item(f"dialog{level}-{i}", "multi_turn_memory", level, 8,
        [{"role": "user", "content": first}], lambda t, g=code: float(g in t),
        turns=turns, script=["OK"] + ["7"] * level + [code], max_tokens=60)

PRICES = {"pen": 3, "book": 12, "lamp": 25, "mug": 7, "cable": 5}
def g_agent(rng, level, i):
    picks = rng.sample(list(PRICES), level); qty = {k: rng.randint(1, 4) for k in picks}
    gold = str(sum(PRICES[k] * q for k, q in qty.items()))
    def env(name, args):
        if name == "get_price": return str(PRICES.get(str(args.get("item")), "unknown item"))
        if name == "calc":
            e = str(args.get("expr", ""))
            return str(eval(e, {"__builtins__": {}})) if re.fullmatch(r"[\d+\-*/() .]+", e) else "bad expression"
        return "unknown tool"
    want = ", ".join(f"{q} x {k}" for k, q in qty.items())
    prompt = ("Tools: get_price {\"item\": name}, calc {\"expr\": arithmetic}. To use a tool reply exactly: CALL tool_name {json args}. "
              "When done reply exactly: FINAL: <number>.\n" f"Task: what is the total cost of {want}?")
    script = [f'CALL get_price {{"item": "{k}"}}' for k in picks]
    script += ['CALL calc {"expr": "' + " + ".join(f"{PRICES[k]}*{qty[k]}" for k in picks) + '"}', f"FINAL: {gold}"]
    return Item(f"agent{level}-{i}", "tool_use_multistep", level, 5,
        [{"role": "user", "content": prompt}], lambda t, g=gold: float(nums(t)[-1:] == [g]),
        agent={"env": env, "max_steps": level + 4}, script=script, max_tokens=120)

def g_fluency(rng, level, i):
    def chk(t):
        w = t.lower().split(); g = list(zip(w, w[1:], w[2:], w[3:]))
        if len(g) < 40: return 0.0
        rep = 1 - len(set(g)) / len(g)
        return 1.0 if rep < 0.1 else max(0.0, 1 - (rep - 0.1) / 0.4)
    gold = " ".join(f"{rng.choice(NOUNS)} {rng.choice(['and','near','by'])} {rng.choice(NOUNS)} {rng.randint(1,99)}" for _ in range(80))
    return Item(f"fluency-{i}", "degeneration", 1, 1,
        [{"role": "user", "content": "Write about 250 words describing a day at a lighthouse."}], chk, script=[gold], max_tokens=500)

SUITE_PLAN = [
    (g_arith, [2, 4, 8, 12]), (g_const, [10, 25, 50, 100]), (g_chain, [2, 4, 6, 8]), (g_vars, [3, 6, 10]),
    (g_needle, [1000, 3000]), (g_json, [1]), (g_code, [1]), (g_dialog, [2, 6]), (g_agent, [2, 3]), (g_fluency, [1]),
]
def build_suite(seed=1, n=6):
    rng = random.Random(seed)
    return [gen(rng, lv, i) for gen, lvls in SUITE_PLAN for lv in lvls for i in range(n)]

# ---------------- running ----------------
def http_chat(url, model="local", seed=1):
    def chat(msgs, max_tokens):
        body = json.dumps({"model": model, "messages": msgs, "temperature": 0, "max_tokens": max_tokens, "seed": seed}).encode()
        t0 = time.perf_counter()
        with urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "application/json"}), timeout=900) as r:
            d = json.load(r)
        m = d["choices"][0]["message"]; tm = d.get("timings", {})
        return Reply(m.get("content") or "", d.get("usage", {}).get("completion_tokens", 0), time.perf_counter() - t0,
                     tm.get("predicted_per_second"), tm.get("prompt_per_second"))
    return chat

def run_item(item, chat):
    msgs, text, t0, ctoks, calls = list(item.messages), "", time.perf_counter(), 0, 0
    def step():
        nonlocal ctoks, calls, text
        r = chat(msgs, item.max_tokens); ctoks += r.ctoks; calls += 1; text = r.text
        msgs.append({"role": "assistant", "content": r.text}); return r
    if item.agent:
        score = 0.0
        for _ in range(item.agent["max_steps"]):
            step(); m = re.search(r"FINAL:\s*(.+)", text)
            if m: score = item.check(m.group(1)); break
            c = re.search(r"CALL\s+(\w+)\s*(\{.*\})", text, re.S)
            try: obs = item.agent["env"](c.group(1), json.loads(c.group(2)))
            except Exception: obs = "ERROR: expected CALL tool {json} or FINAL: x"
            msgs.append({"role": "user", "content": "RESULT: " + obs})
    else:
        step()
        for turn in item.turns:
            msgs.append({"role": "user", "content": turn}); step()
        score = item.check(text)
    return {"id": item.id, "family": item.family, "level": item.level, "score": score, "ctoks": ctoks,
            "secs": round(time.perf_counter() - t0, 3), "calls": calls, "truncated": ctoks >= item.max_tokens * calls and calls > 0}

# ---------------- mock models (validate scoring and statistics without a GPU) ----------------
def mock_chat_factory(strength, seed=7):
    def bind(item):
        rng = random.Random(f"{seed}-{item.id}-{strength}")
        p = min(0.98, strength * (item.level / item.max_level + 0.15))
        script = list(item.script)
        if script and rng.random() < p:
            s = script[-1]; d = [k for k, c in enumerate(s) if c.isdigit()]
            script[-1] = (s[:(k := rng.choice(d))] + str((int(s[k]) + 1) % 10) + s[k + 1:]) if d else s[: int(len(s) * 0.6)]
        def chat(msgs, max_tokens):
            k = sum(m["role"] == "assistant" for m in msgs)
            return Reply(script[min(k, len(script) - 1)], 20, 0.01)
        return chat
    return bind

# ---------------- statistics ----------------
def mean(x): return sum(x) / len(x) if x else float("nan")
def boot_ci(vals, B=2000, seed=0):
    r = random.Random(seed); n = len(vals)
    ms = sorted(mean([vals[r.randrange(n)] for _ in range(n)]) for _ in range(B))
    return ms[int(.025 * B)], ms[int(.975 * B)]

def compare(ref, cand, weights=None):
    """Paired comparison per family. retention = cand/ref; diff CI from paired bootstrap."""
    rmap = {r["id"]: r["score"] for r in ref}; out = {}
    fams = sorted({r["family"] for r in cand})
    for f in fams:
        pairs = [(rmap[c["id"]], c["score"]) for c in cand if c["family"] == f and c["id"] in rmap]
        d = [b - a for a, b in pairs]; mr, mc = mean([a for a, _ in pairs]), mean([b for _, b in pairs])
        lo, hi = boot_ci(d)
        out[f] = {"ref": mr, "cand": mc, "retention": (mc / mr) if mr > 0 else float("nan"), "diff": mean(d),
                  "ci": (lo, hi), "real_drop": hi < 0, "n": len(pairs)}
    ret = [max(v["retention"], 0.01) for v in out.values() if v["retention"] == v["retention"]]
    w = [(weights or {}).get(f, 1.0) for f, v in out.items() if v["retention"] == v["retention"]]
    gm = math.exp(sum(wi * math.log(x) for wi, x in zip(w, ret)) / sum(w)) if ret else float("nan")
    return out, {"weakest_link": min(ret), "geomean": gm}

def break_levels(results, thr=0.8):
    by = {}
    for r in results: by.setdefault((r["family"], r["level"]), []).append(r["score"])
    best = {}
    for (f, lv), s in sorted(by.items()):
        if mean(s) >= thr: best[f] = lv
    return best

def speed_summary(results):
    ok = [r for r in results if r["secs"] > 0 and r["ctoks"] > 0]
    tps = [r["ctoks"] / r["secs"] for r in ok]
    correct = sum(r["score"] for r in results)
    return {"mean_tok_s": mean(tps), "tokens_per_point": sum(r["ctoks"] for r in results) / max(correct, 1e-9),
            "points_per_min": correct / max(sum(r["secs"] for r in results) / 60, 1e-9),
            "truncated": sum(bool(r["truncated"]) for r in results)}

def print_cmp(name, out, agg):
    print(f"\n== {name}: weakest-link {agg['weakest_link']:.2f} | geomean {agg['geomean']:.2f}")
    for f, v in out.items():
        flag = "DROP" if v["real_drop"] else ("noise" if abs(v["diff"]) > 0 else "same")
        print(f"  {f:20s} ref {v['ref']:.2f} cand {v['cand']:.2f} ret {v['retention']:.2f} "
              f"diff {v['diff']:+.2f} [{v['ci'][0]:+.2f},{v['ci'][1]:+.2f}] {flag}")

def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("demo")
    r = sp.add_parser("run"); r.add_argument("--url", required=True); r.add_argument("--out", required=True)
    r.add_argument("--seed", type=int, default=1); r.add_argument("--n", type=int, default=6)
    c = sp.add_parser("compare"); c.add_argument("ref"); c.add_argument("cand")
    a = ap.parse_args()
    if a.cmd == "demo":
        suite = build_suite(1, 8); print(f"{len(suite)} items, suite {SUITE_VERSION}")
        ref = [run_item(it, mock_chat_factory(0.0)(it)) for it in suite]
        print("oracle score:", round(mean([x["score"] for x in ref]), 3), "(should be 1.0)")
        for s in (0.1, 0.3, 0.6, 1.0):
            cand = [run_item(it, mock_chat_factory(s)(it)) for it in suite]
            out, agg = compare(ref, cand); print_cmp(f"degraded strength {s}", out, agg)
            print("  break levels (>=0.8):", break_levels(cand))
    elif a.cmd == "run":
        chat = http_chat(a.url, seed=a.seed); res = []
        for it in build_suite(a.seed, a.n):
            res.append(run_item(it, chat)); print(res[-1]["id"], round(res[-1]["score"], 2), flush=True)
        json.dump({"suite": SUITE_VERSION, "seed": a.seed, "results": res, "speed": speed_summary(res)}, open(a.out, "w"), indent=1)
    else:
        ref, cand = (json.load(open(p))["results"] for p in (a.ref, a.cand)); out, agg = compare(ref, cand); print_cmp(a.cand, out, agg)

if __name__ == "__main__":
    main()
