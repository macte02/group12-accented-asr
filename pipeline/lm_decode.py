"""n-gram LM in CTC beam search (pyctcdecode + KenLM), on the log-probs cached by run_ctc.

    python -m pipeline.lm_decode download              # LibriSpeech 4-gram into data/lm/ (once)
    python -m pipeline.lm_decode tune wav2vec2-large   # alpha/beta grid on 1,000 dev utterances
    python -m pipeline.lm_decode labels mms-1b-all     # only if labels.json is missing (older runs)
    python -m pipeline.lm_decode decode wav2vec2-large # best alpha/beta on all of dev and test
    python -m pipeline.score wav2vec2-large-lm test     # then score like any other model

No GPU needed: everything runs on the cached frame log-probabilities, so this can run on any machine
that has the cache/ folder (Linux, macOS or WSL; KenLM is hard to build on plain Windows).

alpha = LM weight, beta = word insertion bonus. They are chosen on dev only, by the same pooled WER the
scorer uses (shared normalizer, total errors / total reference words). The LM results go in the report
for test only (Table 4); dev numbers are tuning data.
"""
import argparse
import gzip
import itertools
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import yaml

from pipeline.ctc import merge_columns
from pipeline.edacc import ROOT
from pipeline.normalize import normalize
from pipeline.runlog import HypWriter

CONFIG = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
LM = CONFIG["lm"]


# ------------------------------------------------------------------ the language model files
def lm_files(name, root=ROOT):
    d = Path(root) / "data" / "lm"
    return {"arpa": d / f"{name}.arpa", "bin": d / f"{name}.bin", "unigrams": d / f"{name}.unigrams.txt"}


def read_unigrams(arpa_path):
    """Words of the ARPA 1-gram section (without <s>, </s>, <unk>). Works on .arpa and .arpa.gz."""
    opener = gzip.open if str(arpa_path).endswith(".gz") else open
    words, inside = [], False
    with opener(arpa_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line == "\\1-grams:":
                inside = True
                continue
            if inside:
                if line.startswith("\\"):
                    break
                parts = line.split("\t")
                if len(parts) >= 2 and parts[1] not in ("<s>", "</s>", "<unk>"):
                    words.append(parts[1])
    if not words:
        raise ValueError(f"no 1-grams found in {arpa_path}")
    return words


def download(name, url, root=ROOT, opener=urllib.request.urlopen):
    """Download a gzipped ARPA LM, unpack it, save its unigram list, and build a KenLM binary if
    KenLM's build_binary tool is installed (much faster to load and smaller in memory)."""
    files = lm_files(name, root)
    files["arpa"].parent.mkdir(parents=True, exist_ok=True)
    if not files["arpa"].exists():
        gz = files["arpa"].with_suffix(".arpa.gz")
        print(f"downloading {url}")
        with opener(url) as r, open(gz, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 20)
        with gzip.open(gz, "rb") as src, open(files["arpa"], "wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
        gz.unlink()
    if not files["unigrams"].exists():
        files["unigrams"].write_text("\n".join(read_unigrams(files["arpa"])) + "\n", encoding="utf-8")
    build_binary = shutil.which("build_binary")
    if build_binary and not files["bin"].exists():
        subprocess.run([build_binary, "trie", str(files["arpa"]), str(files["bin"])], check=True)
    print("LM ready:", files["bin"] if files["bin"].exists() else files["arpa"])
    return files


def lm_path(name, root=ROOT):
    files = lm_files(name, root)
    for key in ("bin", "arpa"):
        if files[key].exists():
            return files[key]
    raise FileNotFoundError(f"LM {name!r} not found in {files['arpa'].parent}; run: python -m pipeline.lm_decode download")


def build_decoder(labels, lm_file, unigrams, alpha, beta):
    from pyctcdecode import build_ctcdecoder

    return build_ctcdecoder(labels, kenlm_model_path=str(lm_file) if lm_file else None, unigrams=unigrams,
                            alpha=alpha, beta=beta)


# ------------------------------------------------------------------ cached acoustic log-probs
def cache_dir(model, split, root=ROOT):
    return Path(root) / "cache" / "logprobs" / f"{model}.{split}"


def load_labels(model, split, root=ROOT):
    """(labels, groups of columns). Older label files list one column per label ("columns")."""
    info = json.loads((cache_dir(model, split, root) / "labels.json").read_text(encoding="utf-8"))
    groups = info.get("groups") or [[c] for c in info["columns"]]
    return info["labels"], groups


def cached_ids(model, split, root=ROOT):
    return sorted(p.stem for p in cache_dir(model, split, root).glob("*.npy") if not p.stem.endswith(".tmp"))


def load_logprobs(model, split, uid, groups, root=ROOT):
    lp = np.load(cache_dir(model, split, root) / f"{uid}.npy").astype(np.float32)
    return merge_columns(lp, groups)


def write_labels(model, root=ROOT):
    """(Re)write labels.json for a model's cached log-probs from its tokenizer, without rerunning it."""
    from pipeline.ctc import load_tokenizer, write_lm_labels

    spec = CONFIG["ctc_models"][model]
    tokenizer = load_tokenizer(spec["hf_id"], spec.get("target_lang"))
    written = []
    for split in ("dev", "test"):
        d = cache_dir(model, split, root)
        if d.exists():
            merged = write_lm_labels(d, tokenizer)
            written.append(d)
    if not written:
        raise FileNotFoundError(f"no cached log-probs for {model}; run pipeline.run_ctc first")
    for label, toks in merged.items():
        print(f"note: tokens {toks} are merged into the LM label {label!r}")
    print("wrote labels.json in", ", ".join(str(d) for d in written))
    return written


# ------------------------------------------------------------------ decoding and WER
def decode_many(decoder, logprobs, beam_width, jobs):
    """Decode a list of log-prob matrices. Uses a fork pool created AFTER the decoder's alpha/beta
    were set (forked workers copy the decoder as it is at fork time). Sequential where fork is
    unavailable (Windows)."""
    if jobs > 1 and "fork" in mp.get_all_start_methods():
        with mp.get_context("fork").Pool(jobs) as pool:
            return decoder.decode_batch(pool, logprobs, beam_width=beam_width)
    return [decoder.decode(lp, beam_width=beam_width) for lp in logprobs]


def pooled_wer(refs, hyps):
    """Same definition as the scorer: shared normalizer, empty references skipped, pooled counts."""
    errors = words = 0
    for ref, hyp in zip(refs, hyps):
        r, h = normalize(ref), normalize(hyp)
        if not r:
            continue
        w = jiwer.process_words(r, h)
        errors += w.substitutions + w.deletions + w.insertions
        words += w.hits + w.substitutions + w.deletions
    return errors / words if words else float("nan")


def references(root=ROOT):
    from pipeline.edacc import load_utterances

    utts = load_utterances()
    return dict(zip(utts.utt_id, utts.reference))


def tuning_ids(model, refs, n, seed, root=ROOT):
    """n random dev utterances that have cached log-probs and a non-empty normalized reference."""
    pool = [u for u in cached_ids(model, "dev", root) if normalize(refs[u])]
    if len(pool) <= n:
        return pool
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(pool, size=n, replace=False).tolist())


def tune(model, lm_name, refs, root=ROOT, alphas=None, betas=None, n=None, beam_width=None, jobs=1, seed=None):
    alphas = alphas or LM["alpha"]
    betas = betas or LM["beta"]
    n = n or LM["tune_utterances"]
    beam_width = beam_width or LM["tune_beam_width"]
    seed = LM["seed"] if seed is None else seed

    labels, groups = load_labels(model, "dev", root)
    ids = tuning_ids(model, refs, n, seed, root)
    if not ids:
        raise ValueError(f"no cached dev log-probs for {model}; run pipeline.run_ctc first")
    lps = [load_logprobs(model, "dev", u, groups, root) for u in ids]
    ref_list = [refs[u] for u in ids]
    lm_file = lm_path(lm_name, root)
    unigrams = lm_files(lm_name, root)["unigrams"].read_text(encoding="utf-8").split()
    print(f"tuning {model} + {lm_name} on {len(ids)} dev utterances, "
          f"{len(alphas)} x {len(betas)} grid, beam {beam_width}")
    decoder = build_decoder(labels, lm_file, unigrams, alphas[0], betas[0])

    rows = []
    greedy = ["".join(labels[i] for i in _collapse(lp.argmax(axis=1))) for lp in lps]
    rows.append({"alpha": 0.0, "beta": 0.0, "wer": pooled_wer(ref_list, greedy), "decoding": "greedy, no LM"})
    for alpha, beta in itertools.product(alphas, betas):
        decoder.reset_params(alpha=alpha, beta=beta)
        start = time.perf_counter()
        hyps = decode_many(decoder, lps, beam_width, jobs)
        wer = pooled_wer(ref_list, hyps)
        rows.append({"alpha": alpha, "beta": beta, "wer": wer, "decoding": "beam + LM"})
        print(f"  alpha {alpha:<5} beta {beta:<5} WER {wer:.2%}  ({time.perf_counter() - start:.0f} s)", flush=True)
    table = pd.DataFrame(rows)
    best = table[table.decoding == "beam + LM"].sort_values(["wer", "alpha"]).iloc[0]
    params = {"model": model, "lm": lm_name, "alpha": float(best.alpha), "beta": float(best.beta),
              "tuning_wer": float(best.wer), "greedy_wer_same_utterances": float(rows[0]["wer"]),
              "tuning_utterances": len(ids), "tune_beam_width": beam_width, "seed": seed, "tuning_ids": ids}
    out = Path(root) / "scores"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{model}-lm.tuning.csv", index=False)
    (out / f"{model}-lm.params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    print(f"best: alpha {best.alpha}, beta {best.beta}, WER {best.wer:.2%} "
          f"(greedy on the same utterances: {rows[0]['wer']:.2%})")
    if best.alpha in (min(alphas), max(alphas)) or best.beta in (min(betas), max(betas)):
        print("NOTE: the best value is on the edge of the grid; widen the grid in config.yaml and retune.")
    return params, table


def _collapse(ids):
    """CTC best-path ids -> label ids (merge repeats); blanks map to "" in labels, so they vanish."""
    out, prev = [], None
    for i in ids:
        if i != prev:
            out.append(i)
        prev = i
    return out


def decode(model, splits=("dev", "test"), root=ROOT, beam_width=None, jobs=1, batch=256, fresh=False):
    params = json.loads((Path(root) / "scores" / f"{model}-lm.params.json").read_text(encoding="utf-8"))
    beam_width = beam_width or LM["beam_width"]
    lm_file = lm_path(params["lm"], root)
    unigrams = lm_files(params["lm"], root)["unigrams"].read_text(encoding="utf-8").split()
    for split in splits:
        labels, groups = load_labels(model, split, root)
        decoder = build_decoder(labels, lm_file, unigrams, params["alpha"], params["beta"])
        path = Path(root) / "hyp" / f"{model}-lm.{split}.jsonl"
        with HypWriter(path, fresh=fresh) as out:
            todo = [u for u in cached_ids(model, split, root) if u not in out.done]
            print(f"{model}-lm {split}: {len(out.done)} already done, {len(todo)} to go "
                  f"(alpha {params['alpha']}, beta {params['beta']}, beam {beam_width})")
            for k in range(0, len(todo), batch):
                part = todo[k:k + batch]
                start = time.perf_counter()
                hyps = decode_many(decoder, [load_logprobs(model, split, u, groups, root) for u in part], beam_width, jobs)
                each = round((time.perf_counter() - start) / len(part), 3)
                for u, h in zip(part, hyps):
                    out.write({"utt_id": u, "hyp": h, "runtime": each})
                print(f"  {k + len(part)} / {len(todo)}", flush=True)
        print("wrote", path)


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="get the LM named in config.yaml (lm.name)")
    d.add_argument("--fallback", action="store_true", help="the small pruned 3-gram instead (lm.fallback_*)")
    t = sub.add_parser("tune", help="alpha/beta grid on dev")
    t.add_argument("model", nargs="?", default=LM["acoustic_model"])
    t.add_argument("--lm", default=None, help="LM name (default: lm.name from config.yaml)")
    t.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    lb = sub.add_parser("labels", help="rewrite labels.json for cached log-probs (no rerun needed)")
    lb.add_argument("model")
    c = sub.add_parser("decode", help="decode dev and test with the tuned alpha/beta")
    c.add_argument("model", nargs="?", default=LM["acoustic_model"])
    c.add_argument("--splits", nargs="+", default=["dev", "test"])
    c.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    c.add_argument("--fresh", action="store_true")
    a = p.parse_args(argv)

    if a.cmd == "download":
        name, url = (LM["fallback_name"], LM["fallback_url"]) if a.fallback else (LM["name"], LM["url"])
        download(name, url)
    elif a.cmd == "labels":
        write_labels(a.model)
    elif a.cmd == "tune":
        tune(a.model, a.lm or LM["name"], references(), jobs=a.jobs)
    else:
        decode(a.model, a.splits, jobs=a.jobs, fresh=a.fresh)


if __name__ == "__main__":
    sys.exit(main())
