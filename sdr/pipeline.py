"""Glue between the entry-point scripts and the original SDR code. No algorithm logic lives here."""
import argparse
import os

from tqdm import tqdm

from .llm_api import gpt_synthetic_prefix
from .metrics import HIDDEN_METRICS
from .mia import MIA_evaluate
from .sdr_loop import prompt_reverse_loop
from .utils import load_json, save_json

REPORTED_METRICS = ["ll", "zlib", "mink_0.2", "recall"]
# The selection score (Stage-1 register, Stage-2 gate and best prompt, reported prompt) is the mean AUC of the four
# reported methods. With paper_selection it is the paper's score, which also includes `ref` (reference-model calibrated
# loss, never reported), so the paper's runs are reproduced exactly. The paper's key orders are kept so that the
# floating-point sums are bit-identical: the order of the original SDR loop, and the order of the paper's tables.
PAPER_LOOP_METRICS = ["ll", "mink_0.2", "recall", "ref", "zlib"]
PAPER_REPORT_METRICS = ["recall", "ll", "ref", "zlib", "mink_0.2"]
RESERVED_KEYS = ("original", "selected")


def avg_auc(result):
    """The reported SDR score: mean AUC-ROC over loss, zlib, Min-K% (20%) and ReCaLL."""
    return sum(result[k]["AUC-ROC"] for k in REPORTED_METRICS) / len(REPORTED_METRICS)


def select_prompt(prompt_results, paper_selection=False):
    """The prompt SDR reports: the Stage-2 prompt with the highest selection score, or None if no Stage-2 round
    passed the gate. With paper_selection it needs the results before `ref` is stripped."""
    keys = PAPER_REPORT_METRICS if paper_selection else REPORTED_METRICS
    cand = {p: r for p, r in prompt_results.items() if p not in RESERVED_KEYS}
    if not cand:
        return None
    return max(cand, key=lambda p: sum(cand[p][k]["AUC-ROC"] for k in keys))


def strip_hidden(result):
    """One detection result without the selection-only metrics."""
    out = {k: v for k, v in result.items() if k not in HIDDEN_METRICS}
    if "average" in out:
        out["average"] = {k: v for k, v in out["average"].items() if k not in HIDDEN_METRICS}
    return out


def finalize(result, paper_selection):
    """The detection result as written: `ref` stripped from every entry, plus "selected" (the reported prompt)."""
    out: dict = {p: strip_hidden(r) for p, r in result.items()}
    out["selected"] = select_prompt(result, paper_selection)
    return out


def with_selection(result):
    """A detection result with "selected". Results written before that field existed came from the paper's
    selection and still carry `ref`, so they are finalized here exactly as run_detection does now."""
    return result if "selected" in result else finalize(result, paper_selection=True)


def summarize(result):
    """Return (baseline score, SDR score, reported prompt) for one detection result (SDR values None if no Stage-2
    round passed the gate)."""
    result = with_selection(result)
    baseline = avg_auc(result["original"])
    prompt = result.get("selected")
    if prompt is None:
        return baseline, None, None
    return baseline, avg_auc(result[prompt]), prompt


def check_inputs(suspect, reference, prefix, min_texts=100):
    for name, texts in (("suspect", suspect), ("reference", reference), ("prefix", prefix)):
        if not isinstance(texts, list) or not all(isinstance(t, str) and t.strip() for t in texts):
            raise ValueError(f"{name} must be a JSON list of non-empty strings")
    if not prefix:
        raise ValueError("prefix needs at least one text (it is the ReCaLL prefix)")
    for name, texts in (("suspect", suspect), ("reference", reference)):
        if len(texts) < min_texts:
            raise ValueError(f"{name} needs at least {min_texts} texts (SDR scores each candidate prompt "
                             f"on {min_texts} suspect + {min_texts} reference texts); got {len(texts)}")
    if len(suspect) != len(reference):
        print(f"Warning: {len(suspect)} suspect vs {len(reference)} reference texts; "
              f"the baseline MIA pairs them and uses the first {min(len(suspect), len(reference))} of each.")


def check_files(templates_path, register_prompts_path, adapter=None):
    """Validate detection inputs on disk before any model is loaded."""
    for name, path in (("templates", templates_path), ("register_prompts", register_prompts_path)):
        if not os.path.isfile(path):
            raise ValueError(f"--{name} file not found: {path}")
    n_templates, n_registers = len(load_json(templates_path)), len(load_json(register_prompts_path))
    if n_templates != n_registers:
        raise ValueError(f"--templates has {n_templates} entries but --register_prompts has {n_registers}; "
                         f"build the templates from the same register prompts")
    if adapter is not None:
        if os.path.isdir(adapter):
            if not os.path.isfile(os.path.join(adapter, "adapter_config.json")):
                raise ValueError(f"--adapter {adapter} has no adapter_config.json")
        elif adapter.count("/") != 1 or adapter.startswith((".", "/", "~")):
            raise ValueError(f"--adapter {adapter} is neither a local directory nor a Hugging Face repo id")


def work_dir_for(out_path):
    """Per-run working directory next to the result file (results/a.json -> results/a/)."""
    return os.path.splitext(os.path.abspath(out_path))[0]


def build_args(model, out_dir, prefix_size=7, dataset_name="custom", sub_data="default", ref_model="none/none", **extra):
    """Namespace carrying the attributes the original library code reads from `args`."""
    return argparse.Namespace(
        model=model if "/" in model else f"local/{model}",
        ref_model=ref_model if "/" in ref_model else f"local/{ref_model}",
        out_dir=out_dir, dataset_name=dataset_name, sub_data=sub_data, prefix_size=prefix_size, **extra)


def run_detection(model, tokenizer, ref_model, suspect, reference, prefix, templates_path, register_prompts_path,
                  out_dir, model_name, ref_model_name="none/none", rounds=10, l=5, m=5, prefix_size=7,
                  paper_selection=False):
    """Baseline MIA on the original texts, then SDR (Stage 1 + `rounds` Stage-2 rounds).

    Candidates are selected by the mean AUC of the four reported methods, or with paper_selection by the paper's
    selection score, which needs `ref_model`. As in the paper, the reference model is then fed the suspect model's
    tokenizer. Returns {inferred prompt: MIA results, ..., "original": baseline MIA results,
    "selected": reported prompt or None}, with `ref` removed from every result.
    """
    if paper_selection and ref_model is None:
        raise ValueError("paper_selection needs the reference model")
    if not paper_selection:
        ref_model = None
    os.makedirs(out_dir, exist_ok=True)
    suspect_path = os.path.join(out_dir, "suspect_texts.json")
    save_json(suspect, suspect_path)
    args = build_args(model_name, os.path.join(out_dir, "mia_logs"), prefix_size=prefix_size, ref_model=ref_model_name,
                      original_path=suspect_path, trigger_path=templates_path, domain_path=register_prompts_path,
                      selection_metrics=PAPER_LOOP_METRICS if paper_selection else REPORTED_METRICS)

    # The baseline is computed on all the texts (paired, so the first min(len) of each list).
    full_data = []
    for nm_data, m_data in zip(reference, suspect):
        full_data.append({"input": nm_data, "label": 0})
        full_data.append({"input": m_data, "label": 1})
    original = MIA_evaluate(args, full_data, model, tokenizer, ref_model, tokenizer, prefix, prefix_size)

    # SDR, in contrast, scores its candidates on random subsets (20 + 20 for screening, at most 100 + 100 for the
    # kept results). That is only to save LLM calls and compute; see the "Speed-up (optional)" comments in
    # sdr_loop.prompt_reverse_loop for what can be removed.
    best_prompts = prompt_reverse_loop(args, suspect, reference, model, tokenizer, ref_model, tokenizer, prefix,
                                       rounds=rounds, l=l, m=m)
    best_prompts["original"] = original
    return finalize(best_prompts, paper_selection)


def launder(texts, secret_prompt):
    """Rewrite every text with the secret prompt, as the data launderer would."""
    return [gpt_synthetic_prefix(t, secret_prompt) for t in tqdm(texts)]
