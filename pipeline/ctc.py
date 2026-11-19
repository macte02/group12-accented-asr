"""CTC models (wav2vec 2.0, MMS): loading, chunked inference for long segments, greedy decoding,
and the label list the LM decoder needs.

Why chunking: EdAcc has 641 segments over 30 s (longest 536 s, 9 of the 33 hours). wav2vec 2.0's
self-attention is quadratic in length, so whole segments run out of GPU memory. Each segment is cut
into overlapping windows; the frames near a window's edge (where the model sees little context) are
thrown away and the windows' centres are joined. Same scheme as Hugging Face's ASR pipeline
(chunk_length_s / stride_length_s), written out here so we also keep the frame log-probabilities
for the LM experiment.

    window  |<-stride->|<----- kept ----->|<-stride->|
    next                          |<-stride->|<----- kept ----->|<-stride->|

The first window keeps its left edge and the last keeps its right edge, so every frame of the
segment comes from exactly one window.
"""
import numpy as np

SR = 16000
MIN_SAMPLES = 1600  # 0.1 s; shorter clips are zero-padded so the CNN front end gives at least a few frames


def window_bounds(n, win, stride):
    """[(start, end, drop_left, drop_right)] in samples, following HF's chunk iterator."""
    if n <= win:
        return [(0, n, 0, 0)]
    step = win - 2 * stride
    if step <= 0:
        raise ValueError("chunk must be longer than two strides")
    out = []
    for start in range(0, n, step):
        end = min(start + win, n)
        first, last = start == 0, end >= n
        out.append((start, end, 0 if first else stride, 0 if last else stride))
        if last:
            break
    return out


def chunked_logprobs(x, forward, chunk_s=20.0, stride_s=2.5, max_batch=8, sr=SR):
    """Frame log-probabilities [frames, vocab] for a whole segment.

    x        prepared model input (already normalized), 1-D float32
    forward  function: float32 array [batch, samples] -> log-probs [batch, frames, vocab]
    """
    if len(x) < MIN_SAMPLES:
        x = np.pad(x, (0, MIN_SAMPLES - len(x)))
    bounds = window_bounds(len(x), int(chunk_s * sr), int(stride_s * sr))
    pieces = [None] * len(bounds)

    # Windows of equal length go through the model together; the (shorter) last one goes alone.
    by_len = {}
    for i, (s, e, _, _) in enumerate(bounds):
        by_len.setdefault(e - s, []).append(i)
    for length, idxs in by_len.items():
        for k in range(0, len(idxs), max_batch):
            batch_idx = idxs[k:k + max_batch]
            batch = np.stack([x[bounds[i][0]:bounds[i][1]] for i in batch_idx])
            out = forward(batch)
            for j, i in enumerate(batch_idx):
                pieces[i] = out[j]

    kept = []
    for (s, e, dl, dr), lp in zip(bounds, pieces):
        ratio = lp.shape[0] / (e - s)
        a = int(round(dl * ratio))
        b = lp.shape[0] - int(round(dr * ratio))
        kept.append(lp[a:b])
    return np.concatenate(kept, axis=0)


def vocab_list(tokenizer):
    """Tokens in id order (index = logit column)."""
    vocab = tokenizer.get_vocab()
    tokens = [None] * (max(vocab.values()) + 1)
    for tok, i in vocab.items():
        tokens[i] = tok
    if any(t is None for t in tokens):
        raise ValueError("tokenizer vocabulary has gaps in its ids")
    return tokens


def greedy_text(logprobs, tokenizer):
    """Best path: argmax per frame over the real labels (blank, delimiter, letters; never <s>, </s>,
    <unk>), then the tokenizer's CTC decode merges repeats and drops blanks."""
    _, cols = real_columns(tokenizer)
    ids = cols[np.asarray(logprobs)[:, cols].argmax(axis=-1)]
    return tokenizer.decode(ids.tolist())


def real_columns(tokenizer):
    """(tokens, column indices) without the special tokens <s>, </s>, <unk>."""
    tokens = vocab_list(tokenizer)
    keep = {tokenizer.pad_token, getattr(tokenizer, "word_delimiter_token", "|")}
    special = {tokenizer.bos_token, tokenizer.eos_token, tokenizer.unk_token} - {None} - keep
    cols = [i for i, t in enumerate(tokens) if t not in special]
    return [tokens[i] for i in cols], np.array(cols)


def lm_labels(tokenizer):
    """Labels for pyctcdecode and, for each label, the logit columns it stands for.

    Blank (the pad token) becomes "", the word delimiter "|" becomes " ", and the other special
    tokens (<s>, </s>, <unk>) are dropped, so they can never end up in a word. Letters are
    upper-cased to match the LibriSpeech LM, whose words are upper case; MMS writes lower case.
    Tokens that become the same label are merged into one, their probabilities added: MMS's English
    vocabulary has two tokens that both upper-case to "I". Returns (labels, groups of columns).
    """
    blank = tokenizer.pad_token
    delim = getattr(tokenizer, "word_delimiter_token", "|")
    tokens, cols = real_columns(tokenizer)
    labels, groups = [], []
    for tok, col in zip(tokens, cols):
        label = "" if tok == blank else " " if tok == delim else tok.upper()
        if label in labels:
            groups[labels.index(label)].append(int(col))
        else:
            labels.append(label)
            groups.append([int(col)])
    if "" not in labels or " " not in labels:
        raise ValueError("expected a blank (pad) token and a word delimiter in the vocabulary")
    return labels, groups


def merged_tokens(tokenizer):
    """{label: [tokens]} for labels that merge more than one token (for reporting)."""
    labels, groups = lm_labels(tokenizer)
    vocab = vocab_list(tokenizer)
    return {lab: [vocab[c] for c in g] for lab, g in zip(labels, groups) if len(g) > 1}


def merge_columns(logprobs, groups):
    """Log-probs [frames, vocab] -> [frames, labels]. A merged label gets the log of the summed
    probabilities of its tokens; a plain label just keeps its column."""
    if all(len(g) == 1 for g in groups):
        return logprobs[:, [g[0] for g in groups]]
    out = np.empty((logprobs.shape[0], len(groups)), dtype=logprobs.dtype)
    for k, g in enumerate(groups):
        out[:, k] = logprobs[:, g[0]] if len(g) == 1 else np.logaddexp.reduce(logprobs[:, g], axis=1)
    return out


def write_lm_labels(cache, tokenizer):
    """Save the LM decoder's labels next to the cached log-probs, so the LM step needs no model files."""
    import json
    from pathlib import Path

    Path(cache).mkdir(parents=True, exist_ok=True)
    labels, groups = lm_labels(tokenizer)
    info = {"labels": labels, "groups": groups, "vocab": vocab_list(tokenizer)}
    (Path(cache) / "labels.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return merged_tokens(tokenizer)


def load_tokenizer(hf_id, target_lang=None):
    """Only the tokenizer of a CTC checkpoint (for writing labels without loading the model)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    if target_lang:
        tokenizer.set_target_lang(target_lang)
    return tokenizer


def load_ctc(hf_id, target_lang=None, device="cpu"):
    """(model, feature_extractor, tokenizer) for a Hugging Face CTC checkpoint.

    For MMS, target_lang picks the language adapter and the matching tokenizer vocabulary.
    """
    import torch
    from transformers import AutoFeatureExtractor, AutoTokenizer, Wav2Vec2ForCTC

    feature_extractor = AutoFeatureExtractor.from_pretrained(hf_id)
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    if target_lang:
        tokenizer.set_target_lang(target_lang)
        model = Wav2Vec2ForCTC.from_pretrained(hf_id, target_lang=target_lang, ignore_mismatched_sizes=True)
        model.load_adapter(target_lang)
    else:
        model = Wav2Vec2ForCTC.from_pretrained(hf_id)
    model.eval().to(device)
    if device != "cpu":
        model.half()
    if model.config.vocab_size != len(vocab_list(tokenizer)):
        raise ValueError(f"model has {model.config.vocab_size} outputs but the tokenizer has "
                         f"{len(vocab_list(tokenizer))} tokens")
    torch.set_grad_enabled(False)
    return model, feature_extractor, tokenizer


def make_forward(model, device="cpu"):
    """Wrap a CTC model as the `forward` function chunked_logprobs expects."""
    import torch

    dtype = next(model.parameters()).dtype

    def forward(batch):
        with torch.inference_mode():
            inp = torch.from_numpy(np.ascontiguousarray(batch)).to(device=device, dtype=dtype)
            logits = model(inp).logits.float()
            return torch.log_softmax(logits, dim=-1).cpu().numpy()

    return forward


def prepare(wav, feature_extractor):
    """Model input for a whole segment: the feature extractor's normalization over the full segment,
    so every window of one segment is scaled the same way."""
    return feature_extractor(wav, sampling_rate=SR, return_tensors="np").input_values[0].astype(np.float32)
