"""The paper's judge for a spelled hole (NCM, arXiv 2610.14162v1; built 14 December 2026, tests first).

What it measures, both on what the reader spells from the printer's OWN codes with nothing handed:
  ROUGE-L of the spelled hole against the true hole, on tokens, a mean over holes. The paper's measure for its
  conditional tasks (section 4.3: XSum). A hole can be spelled rightly in more ways than one, so this moves
  where exact agreement cannot.
  The perplexity of the spelled hole's TEXT under a language model that is not ours: the paper's Gen. PPL
  (section 4.2 and Appendix E.1), its measure of generation quality. The paper's reference is GPT-2-large; here
  the model is whichever is in the local cache and fits the card, named by the flag, by default GPT-2.
What it never does: talk to the network (the cache only), stop the training, or write a zero for a number it
does not have (a missing number is None).
"""
from __future__ import annotations

import os
import torch

MAX_TEXT_TOKENS = 2048
_FAILS_ALLOWED = 3
_DEFAULT_WINDOW, _DEFAULT_VOCAB = 1024, 50257        # GPT-2 small's own; a model's config overrides both


def _f1_of_run(common: int, a: int, b: int) -> float:
    if common == 0:
        return 0.0
    p, r = common / a, common / b
    return 2 * p * r / (p + r)


def _lcs_f1(pred: list[int], true: list[int]) -> float:
    """F of the longest common run of two token lists, counted as tokens (the library's rougeL on words, by hand)."""
    if not pred or not true:
        return 0.0
    best = [0] * (len(true) + 1)
    for x in pred:
        new = [0]
        for j, y in enumerate(true):
            new.append(best[j] + 1 if x == y else max(best[j + 1], new[j]))
        best = new
    return _f1_of_run(best[-1], len(pred), len(true))


def rouge_l(pred: torch.Tensor, true: torch.Tensor) -> float:
    """Percent: the mean over holes of the token ROUGE-L F of the spelled hole `pred` against the true hole `true`,
    both [holes, tokens]. A shape mismatch is refused: nothing is trimmed to fit."""
    if pred.shape != true.shape or pred.dim() != 2:
        raise ValueError(f"rouge_l wants two [holes, tokens] with the same number of tokens, got {tuple(pred.shape)} "
                         f"and {tuple(true.shape)}: nothing is trimmed to fit")
    if pred.shape[0] == 0 or pred.shape[1] == 0:
        return 0.0
    p, t = pred.cpu().tolist(), true.cpu().tolist()
    return 100.0 * sum(_lcs_f1(a, b) for a, b in zip(p, t, strict=True)) / len(p)


def _device_of(lm: torch.nn.Module) -> torch.device:
    p = next(lm.parameters(), None)
    return p.device if p is not None else torch.device("cpu")


@torch.no_grad()
def perplexity_of(lm: torch.nn.Module, ids: torch.Tensor) -> float:
    """exp of the mean negative log-likelihood, over [1, tokens], of every token after the first."""
    if ids.dim() != 2 or ids.shape[0] != 1 or ids.shape[1] < 2:
        raise ValueError(f"perplexity_of wants [1, tokens] with two or more tokens, got {tuple(ids.shape)}")
    ids = ids.to(_device_of(lm))
    logits = lm(input_ids=ids).logits[0].float()
    return float(torch.nn.functional.cross_entropy(logits[:-1], ids[0, 1:], reduction="mean").exp())


class Judge:
    """Scores the exam's spelled holes. Built with a model name (the local cache only) or around a model a test
    made. Its language model can fail: a cache without it, a card without room, a text that will not tokenize.
    Each failure is said; after `_FAILS_ALLOWED` the language model is off for the rest of the run and the
    perplexity reads None. ROUGE-L never depends on it. The training is never stopped."""

    def __init__(self, model_name: str = "gpt2", device: str = "cpu", say=print):
        # THE JUDGE'S MODEL LIVES ON THE PROCESSOR, whatever device is asked (15 December 2026). A card's assert is
        # sticky: every call after it fails, and three attempts of the recipe run died at their first save for one
        # raised inside this judge. On the processor a failure is an exception and nothing else.
        self.say, self.device, self.lm, self.tok = say, "cpu", None, None
        self.window, self.vocab = _DEFAULT_WINDOW, _DEFAULT_VOCAB
        self.fails, self.off = 0, None
        if model_name in ("", "none"):
            self.off = "no language model asked (--judge-model none)"
            return
        try:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(model_name)
            try:
                self.lm = AutoModelForCausalLM.from_pretrained(model_name)
            except TypeError:                                     # an older library spells it the old way
                self.lm = AutoModelForCausalLM.from_pretrained(model_name)
            self.lm = self.lm.eval()
            self.window = int(getattr(self.lm.config, "max_position_embeddings", None) or _DEFAULT_WINDOW)
            self.vocab = int(getattr(self.lm.config, "vocab_size", None) or _DEFAULT_VOCAB)
            for p in self.lm.parameters():
                p.requires_grad_(False)
        except Exception as e:                                    # the cache, the memory, the architecture
            self.lm, self.tok, self.off = None, None, f"{type(e).__name__}: {e}"[:240]
            self.say(f"THE JUDGE: its language model {model_name} is off this run: {self.off}")

    @classmethod
    def with_model(cls, lm, tok=None, say=print) -> "Judge":
        j = cls("none", "cpu", say=say)
        j.off, j.lm, j.tok = None, lm, tok
        cfg = getattr(lm, "config", None)
        if cfg is not None:
            j.window = int(getattr(cfg, "max_position_embeddings", None) or _DEFAULT_WINDOW)
            j.vocab = int(getattr(cfg, "vocab_size", None) or _DEFAULT_VOCAB)
        return j

    def _failed(self, where: str, e: Exception) -> None:
        self.fails += 1
        self.say(f"THE JUDGE: {where}: {type(e).__name__}: {e}"[:240])
        if self.fails >= _FAILS_ALLOWED:
            self.off = f"{self.fails} failures, the last: {type(e).__name__}: {e}"[:200]
            self.say(f"THE JUDGE: its language model is off from this exam on ({self.off}). ROUGE-L goes on.")
            self.lm, self.tok = None, None

    def perplexity(self, spelled: torch.Tensor, tokenizer) -> float | None:
        """The spelled holes' text under the language model: exp of the mean nll per token over all the holes."""
        if self.lm is None or self.tok is None or tokenizer is None:
            return None
        total, count = 0.0, 0
        for row in spelled.cpu().tolist():
            try:
                text = tokenizer.batch_decode([row], skip_special_tokens=True)[0]
                # cut to the model's OWN window: GPT-2's is 1,024, and beyond it a card's position lookup asserts
                ids = self.tok(text, add_special_tokens=False, truncation=True, max_length=min(MAX_TEXT_TOKENS, self.window))["input_ids"]
                if torch.is_tensor(ids):
                    ids = ids.tolist()
                if ids and isinstance(ids[0], (list, tuple)):      # one text comes back as a batch of one
                    ids = ids[0]
                ids = ids[:self.window]                           # the cut is the judge's own, never the tokenizer's
                if len(ids) < 2:
                    continue
                ids = torch.tensor([ids])                         # on the processor, checked before any model is asked
                if int(ids.max()) >= self.vocab:
                    raise ValueError(f"a token {int(ids.max())} is beyond the model's vocabulary of {self.vocab}")
                logits = self.lm(input_ids=ids).logits[0].float()
                total += float(torch.nn.functional.cross_entropy(logits[:-1], ids[0, 1:], reduction="sum"))
                count += ids.shape[1] - 1
            except Exception as e:
                self._failed("a hole could not be read by its language model", e)
                return None
        return float(torch.tensor(total / count).exp()) if count else None

    def score(self, spelled: torch.Tensor, truth: torch.Tensor, tokenizer) -> dict:
        """{"hole_rouge_l_percent": float, "hole_text_ppl": float | None, "truth_text_ppl": float | None} for one
        exam. The truth's own perplexity is the paper's Data row (Table 8): the spelling is read against it, because
        a low perplexity alone also belongs to repetitive text (the paper says so of its own table)."""
        out = {"hole_rouge_l_percent": round(rouge_l(spelled, truth), 3), "hole_text_ppl": None, "truth_text_ppl": None}
        ppl = self.perplexity(spelled, tokenizer)
        out["hole_text_ppl"] = round(ppl, 3) if ppl is not None and ppl == ppl else None
        if out["hole_text_ppl"] is not None:
            base = self.perplexity(truth, tokenizer)
            out["truth_text_ppl"] = round(base, 3) if base is not None and base == base else None
        return out
