"""The paper's judge for a spelled hole (NCM, sections 4.3 and E.1; written 14 December 2026, BEFORE the module).

Two measures, both on what the reader spells from the printer's own codes, nothing handed:
  ROUGE-L of the spelled hole against the true hole, on tokens: the paper's measure for conditional generation.
  The perplexity of the spelled hole's TEXT under a language model that is not ours: the paper's Gen. PPL.
The lesson's own needle (codes equal to the codebook's) stays as it was; this is the paper's pair beside it.
"""
import pytest
import torch

from scripts.writer_exp import printer_judge as PJ


def _tiny_lm(vocab: int = 11) -> torch.nn.Module:
    from transformers import GPT2Config, GPT2LMHeadModel
    torch.manual_seed(0)
    return GPT2LMHeadModel(GPT2Config(vocab_size=vocab, n_positions=64, n_layer=1, n_embd=8, n_head=2)).eval()


# ---------- ROUGE-L ----------

def test_rouge_l_is_the_longest_common_run_as_f_on_tokens():
    pred, true = torch.tensor([[1, 2, 3]]), torch.tensor([[1, 4, 3]])      # the common run is 1, 3
    assert PJ.rouge_l(pred, true) == pytest.approx(200 / 3, abs=0.01)     # two of three each way


def test_rouge_l_blind_spots():
    same = torch.tensor([[5, 6, 7, 8]])
    assert PJ.rouge_l(same, same.clone()) == pytest.approx(100.0)
    assert PJ.rouge_l(torch.tensor([[1, 2, 3]]), torch.tensor([[4, 5, 6]])) == 0.0
    assert PJ.rouge_l(torch.tensor([[1, 2]]), torch.tensor([[2, 1]])) == pytest.approx(50.0)   # a run, not a bag


def test_rouge_l_equals_the_library_on_words():
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    pairs = [("the cat sat on the mat", "the cat ran on a mat"), ("return x plus one", "return x minus one"),
             ("a b c d", "d c b a")]                    # words only: the library drops punctuation, ids do not
    words = sorted({w for p, t in pairs for w in p.split()} | {w for p, t in pairs for w in t.split()})
    n = {w: i + 1 for i, w in enumerate(words)}
    for p, t in pairs:
        pred, true = torch.tensor([[n[w] for w in p.split()]]), torch.tensor([[n[w] for w in t.split()]])
        assert PJ.rouge_l(pred, true) == pytest.approx(100 * sc.score(t, p)["rougeL"].fmeasure, abs=0.01)


def test_rouge_l_is_a_mean_over_holes_and_a_shape_mismatch_is_refused():
    pred = torch.tensor([[1, 2, 3], [1, 2, 3]])
    true = torch.tensor([[1, 2, 3], [7, 8, 9]])
    assert PJ.rouge_l(pred, true) == pytest.approx(50.0)
    with pytest.raises(ValueError, match="same number of tokens"):
        PJ.rouge_l(pred, true[:, :2])


# ---------- perplexity ----------

def test_perplexity_is_exp_of_the_mean_nll_of_every_token_after_the_first():
    lm, ids = _tiny_lm(), torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]])
    with torch.no_grad():
        logits = lm(input_ids=ids).logits[0]
        nll = torch.nn.functional.cross_entropy(logits[:-1], ids[0, 1:], reduction="mean")
    assert PJ.perplexity_of(lm, ids) == pytest.approx(float(nll.exp()), rel=1e-4)


def _certain() -> torch.nn.Module:
    """A language model that always says token 7 next, with certainty."""
    from types import SimpleNamespace

    class Certain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.zeros(11))
            with torch.no_grad():
                self.bias[7] = 50.0

        def forward(self, input_ids):
            return SimpleNamespace(logits=self.bias.expand(input_ids.shape[0], input_ids.shape[1], -1))

    return Certain()


def test_perplexity_is_one_for_text_the_model_is_sure_of_and_vast_for_text_it_is_not():
    lm = _certain()
    assert PJ.perplexity_of(lm, torch.tensor([[0, 7, 7, 7, 7]])) == pytest.approx(1.0, rel=1e-3)
    assert PJ.perplexity_of(lm, torch.tensor([[0, 1, 1, 1, 1]])) > 1e6


def test_the_exams_perplexity_is_over_tokens_not_a_mean_of_holes():
    """Two holes, one spelled as the model expects (three sure tokens) and one not (three impossible ones at 50
    nats): exp of the mean nll over all six tokens, exp of 25. The mean of the holes' perplexities would be vast."""
    j = PJ.Judge.with_model(_certain(), tok=_Tok(), say=lambda m: pytest.fail(m))
    spelled = torch.tensor([[0, 7, 7, 7], [0, 1, 1, 1]])
    out = j.score(spelled, spelled.clone(), tokenizer=_Tok())
    assert out["hole_text_ppl"] == pytest.approx(float(torch.tensor(25.0).exp()), rel=1e-4)


# ---------- the judge ----------

def test_the_judge_without_a_language_model_gives_rouge_and_says_none_never_zero():
    j = PJ.Judge("none", "cpu", say=lambda m: pytest.fail(f"nothing to say: {m}"))
    out = j.score(torch.tensor([[1, 2, 3]]), torch.tensor([[1, 2, 3]]), tokenizer=None)
    assert out == {"hole_rouge_l_percent": 100.0, "hole_text_ppl": None, "truth_text_ppl": None}


def test_the_judge_reads_the_truth_beside_the_spelling_so_a_low_number_cannot_lone():
    """A spelling that is only easy to predict (repetition) scores low on its own; the truth's own perplexity beside
    it is the paper's Data row. Here the spelling is three sure tokens (perplexity 1) and the truth three impossible
    ones (exp of 50): the two numbers must differ."""
    j = PJ.Judge.with_model(_certain(), tok=_Tok(), say=lambda m: pytest.fail(m))
    out = j.score(torch.tensor([[0, 7, 7, 7]]), torch.tensor([[0, 1, 1, 1]]), tokenizer=_Tok())
    assert out["hole_text_ppl"] == pytest.approx(1.0, rel=1e-3) and out["truth_text_ppl"] > 1e6


class _Tok:
    """A tokenizer in miniature: ids to words and back, one token one word."""
    def batch_decode(self, rows, **_):
        return [" ".join(str(int(i)) for i in r) for r in rows]

    def __call__(self, texts, **_):
        texts = [texts] if isinstance(texts, str) else texts
        return {"input_ids": torch.tensor([[int(w) for w in t.split()] for t in texts])}


def test_the_judge_with_a_language_model_reads_the_spelled_text_not_the_ids():
    lm = _tiny_lm()
    j = PJ.Judge.with_model(lm, tok=_Tok(), say=lambda m: pytest.fail(m))
    out = j.score(torch.tensor([[3, 1, 4]]), torch.tensor([[3, 1, 4]]), tokenizer=_Tok())
    assert out["hole_rouge_l_percent"] == 100.0
    assert out["hole_text_ppl"] == pytest.approx(PJ.perplexity_of(lm, torch.tensor([[3, 1, 4]])), rel=1e-4)


def test_a_judge_whose_language_model_fails_mid_exam_says_it_once_and_keeps_rouge():
    class Boom(torch.nn.Module):
        def __call__(self, **_):
            raise RuntimeError("no memory left on the card")

    said = []
    j = PJ.Judge.with_model(Boom(), tok=_Tok(), say=said.append)
    out = j.score(torch.tensor([[3, 1, 4]]), torch.tensor([[3, 1, 4]]), tokenizer=_Tok())
    assert out == {"hole_rouge_l_percent": 100.0, "hole_text_ppl": None, "truth_text_ppl": None}
    assert len(said) == 1 and "no memory left" in said[0]


# ---------- 15 December 2026: three attempts of the recipe run lost at the end of their first window ----------

class _Windowed:
    """A language model with a window of 8 positions and a vocabulary of 11, like a card's: it refuses when asked
    beyond either. A real card's refusal is an assert, and that is sticky: every call after it fails."""

    def __init__(self):
        from types import SimpleNamespace
        self.config = SimpleNamespace(max_position_embeddings=8, vocab_size=11)
        self.calls = []

    def __call__(self, input_ids=None, **_):
        from types import SimpleNamespace
        self.calls.append(tuple(input_ids.shape))
        assert input_ids.shape[1] <= 8, f"the window is 8, asked for {input_ids.shape[1]}"
        assert int(input_ids.max()) < 11, "a token beyond the vocabulary"
        return SimpleNamespace(logits=torch.zeros(input_ids.shape[0], input_ids.shape[1], 11))


class _CharTok:
    """The judge's own tokenizer: one token a character, so a long text becomes a long row."""

    def __call__(self, texts, **_):
        texts = [texts] if isinstance(texts, str) else texts
        return {"input_ids": [[int(c) % 10 for c in t.replace(" ", "")] for t in texts]}


def test_a_text_longer_than_the_model_s_window_is_cut_to_the_window_never_beyond_it():
    """The fault of 15 December: the judge let a text run to 2,048 tokens and GPT-2's window is 1,024. The card's
    assert was sticky, the save at the window's end died, and the run died with it, three times."""
    lm = _Windowed()
    j = PJ.Judge.with_model(lm, tok=_CharTok(), say=lambda m: pytest.fail(m))
    ppl = j.perplexity(torch.tensor([[1] * 40]), _Tok())        # forty of our tokens: a text far beyond the window
    assert ppl is not None and lm.calls and all(n <= 8 for _, n in lm.calls), lm.calls


def test_a_token_beyond_the_vocabulary_is_refused_on_the_cpu_before_the_model_is_asked():
    lm, said = _Windowed(), []

    class _Rogue(_CharTok):                                   # a tokenizer that hands out one id too many
        def __call__(self, texts, **_):
            return {"input_ids": [[1, 2, 99]]}

    j = PJ.Judge.with_model(lm, tok=_Rogue(), say=said.append)
    assert j.perplexity(torch.tensor([[3, 1, 4]]), _Tok()) is None
    assert lm.calls == [], "the model was asked"
    assert said and "vocabulary" in said[0]


def test_the_judge_s_model_never_sits_on_the_card_whatever_device_is_asked():
    """A card assert is sticky: it killed the run's save on 15 December. The judge's model lives on the processor,
    where a failure is an exception and nothing else; its window and vocabulary come from its own config."""
    j = PJ.Judge("gpt2", device="cuda", say=lambda m: None)
    assert j.off is None and j.lm is not None and next(j.lm.parameters()).device.type == "cpu"
    assert j.window == 1024 and j.vocab == 50257
