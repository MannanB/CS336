import csv
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

root = Path(__file__).resolve().parents[2]
directory = Path(__file__).resolve().parent
tex_directory = directory.relative_to(root).as_posix()


def rows(run):
    path = directory / f"{run}.csv"
    if not path.exists():
        return []
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def curve(runs, x="step", log_loss=False):
    available = [(name, label) for name, label in runs if rows(name)]
    if not available:
        return ""
    xlabel = {"step": "Step", "seconds": "Elapsed seconds", "tokens": "Tokens processed"}[x]
    lines = [
        r"\begin{center}",
        r"\begin{tikzpicture}",
        r"\begin{axis}[width=.91\linewidth,height=5.5cm,ylabel={Validation loss},"
        + f"xlabel={{{xlabel}}},"
        + ("ymode=log," if log_loss else "")
        + r"legend style={font=\scriptsize,at={(0.5,-0.24)},anchor=north},"
        + r"legend columns=3,unbounded coords=jump]",
    ]
    for name, label in available:
        lines.extend((
            rf"\addplot+[mark=none] table[x={x},y=val_loss,col sep=comma]"
            rf" {{{tex_directory}/{name}.csv}};",
            rf"\addlegendentry{{{label}}}",
        ))
    lines.extend((r"\end{axis}", r"\end{tikzpicture}", r"\end{center}"))
    return "\n".join(lines)


def last(run):
    records = rows(run)
    if not records:
        return ""
    record = records[-1]
    loss = float(record["val_loss"])
    value = f"{loss:.3f}" if math.isfinite(loss) else "non-finite"
    return f"{value} at step {int(record['step']):,}"


def sample(corpus):
    path = directory / f"{corpus}-generated.txt"
    label = "Longer run."
    if not path.exists() and corpus == "tinystories":
        for step in (2000, 500):
            interim = directory / f"tinystories-step{step}-generated.txt"
            if interim.exists():
                path = interim
                label = f"Step {step:,} checkpoint."
                break
    if not path.exists():
        path = directory / f"{corpus}-pilot-generated.txt"
        label = "Pilot checkpoint."
    if path.exists():
        raw = path.read_text().strip()
        from textwrap import fill

        wrapped = "\n".join(fill(line, width=76) for line in raw.splitlines())
        metadata = path.with_suffix(".log")
        if metadata.exists():
            stats = dict(field.split("=", 1) for field in metadata.read_text().strip().split()
                         if "=" in field)
            if "generated_tokens" in stats:
                label += f" Generated {int(stats['generated_tokens'])} tokens"
                label += ", ending at the end-of-text token." if stats.get("stopped_at_eos") == "True" else "."
        return label + "\n\\begin{quote}\n\\small\\begin{verbatim}\n" + wrapped + "\n\\end{verbatim}\n\\end{quote}\n"
    return ""


def title(name, heading):
    return rf"\problem{{{name.replace('_', chr(92) + '_')}}}{{{heading}}}"


def compare(first, second, first_label, second_label):
    a, b = rows(first), rows(second)
    if not (a and b) or a[-1]["step"] != b[-1]["step"]:
        return ""
    loss_a, loss_b = float(a[-1]["val_loss"]), float(b[-1]["val_loss"])
    gap = loss_b - loss_a
    better = first_label if gap >= 0 else second_label
    return f"{better} finished {abs(gap):.3f} lower in validation loss in this run."


rates = ("0.0003", "0.001", "0.003", "0.01", "0.03", "0.1", "1.0")
lr_runs = [(f"lr-{rate}", rate) for rate in rates]
batch_runs = [(f"batch-{batch}", str(batch)) for batch in (1, 8, 32, 48, 56, 64, 128, 256, 512)]
batch_completed = [(label, rows(name)[-1]) for name, label in batch_runs
                   if rows(name) and int(rows(name)[-1]["tokens"]) == 131072]
batch_summary = ""
if len(batch_completed) > 1:
    fastest_label, fastest = min(batch_completed, key=lambda pair: float(pair[1]["seconds"]))
    best_label, best = min(batch_completed, key=lambda pair: float(pair[1]["val_loss"]))
    batch_summary = (f"Batch {fastest_label} finished fastest at {float(fastest['seconds']):.1f} seconds. "
                     f"Batch {best_label} had the lowest validation loss, {float(best['val_loss']):.3f}. "
                     "At this small token budget, the larger batches get very few chances to update the model.")
    for name, label in batch_runs:
        path = directory / f"{name}.log"
        if path.exists() and "out of memory" in path.read_text().lower():
            batch_summary += f" Batch {label} exceeded the configured MPS allocation limit."
parts = [
    title("decoding", "Decoding"),
    "I sample from the last token's logits after dividing by the temperature. "
    "For top-$p$, I sort the probabilities and keep the shortest prefix that reaches $p$. "
    "Generation stops at the end-of-text token or the token limit.",
    title("experiment_log", "Experiment logging"),
    r"Each run records the config in JSON and logs training loss, validation loss, learning rate, step, tokens, and elapsed seconds in CSV. "
    r"I use the same sampled validation windows for comparisons within each dataset. The model has 4 layers, 16 heads, width 512, "
    r"and context length 256. I ran on the Apple M5 using PyTorch's MPS backend. "
    r"The run commands and logs are in \texttt{assignment1-basics/experiments}. "
    r"The short sweeps use the same seed (42), and the two long runs each use 5,000 steps, batch size 32, and a 250-step warmup.",
    title("learning_rate", "Tune the learning rate"),
    r"I started at $3\times10^{-4}$, increased the peak rate roughly logarithmically, "
    r"and held the seed, batch size (8), 80-step budget, warmup fraction, and AdamW settings fixed.",
    " ".join(f"Peak LR {label} gave {last(name)}." for name, label in lr_runs if last(name)),
    curve(lr_runs, log_loss=True),
    curve(lr_runs, "seconds", log_loss=True),
]
complete = [(float(rows(name)[-1]["val_loss"]), label) for name, label in lr_runs
            if rows(name) and int(rows(name)[-1]["step"]) == 80 and math.isfinite(float(rows(name)[-1]["val_loss"]))]
if complete:
    best_loss, best_lr = min(complete)
    large = [(label, max(float(row["val_loss"]) for row in rows(name)))
             for name, label in lr_runs if rows(name) and float(label) > float(best_lr)]
    if large:
        high_label, high_loss = max(large, key=lambda pair: float(pair[0]))
        parts.append(f"The best completed sweep run was {best_lr} with validation loss {best_loss:.3f}. "
                     + (f"At {high_label}, the loss became non-finite." if not math.isfinite(high_loss)
                        else f"At {high_label}, validation loss spiked to {high_loss:.3f}. "
                             "The large updates were unstable even though cosine decay later reduced the loss."))
    threshold_steps = {
        name: next((int(row["step"]) for row in rows(name) if float(row["val_loss"]) < 4.5), None)
        for name in ("lr-0.001", "lr-0.003")
    }
    if all(threshold_steps.values()):
        parts.append(f"The 0.001 and 0.003 runs first logged loss below 4.5 at steps "
                     f"{threshold_steps['lr-0.001']} and {threshold_steps['lr-0.003']}, respectively. "
                     "Increasing the peak rate past 0.001 did not speed up convergence in this sweep.")
if last("tinystories"):
    completed_steps = int(rows("tinystories")[-1]["step"])
    reached = float(rows("tinystories")[-1]["val_loss"]) <= 2.0
    parts.append(f"The longer TinyStories run reached {last('tinystories')} after "
                 f"{int(rows('tinystories')[-1]['tokens']):,} tokens. "
                 + ("This meets the low-resource target of 2.00." if reached else
                    "The latest loss is above the low-resource target of 2.00.")
                 + (" The run is still below the planned 5,000-step budget." if completed_steps < 5000 else ""))
    parts.append(curve([("tinystories", "TinyStories")]))
elif last("tinystories-pilot"):
    parts.append(f"The TinyStories pilot reached {last('tinystories-pilot')}.")
settings = [("context-128", "Context 128"), ("vocab-4096", "Vocab 4,096"), ("optimizer-alt", "Alternate AdamW")]
if any(last(name) for name, _ in settings):
    parts.append(" ".join(f"{label} gave {last(name)}." for name, label in settings if last(name)))
    parts.append("The vocabulary change also changes token boundaries, so per-token loss and perplexity are not directly comparable across the two vocabularies.")
    parts.append(curve(settings + [("lr-0.001", "Sweep baseline")], "seconds"))
    if rows("context-128") and rows("lr-0.001"):
        short, base = [rows(name)[-1] for name in ("context-128", "lr-0.001")]
        if short["step"] == base["step"]:
            parts.append(f"Context 128 took {float(short['seconds']) / int(short['step']):.3f} seconds per step on average "
                         f"versus {float(base['seconds']) / int(base['step']):.3f} at context 256. "
                         "The shorter context also processed half as many tokens at the same step count.")
    data = directory.parent / "data" / "experiments"
    small_vocab_data = data / "ts-small-vocab-val.bin"
    base_vocab_data = data / "ts-val.bin"
    if last("vocab-4096") and small_vocab_data.exists() and base_vocab_data.exists():
        parts.append(f"The same validation text encoded to {small_vocab_data.stat().st_size // 2:,} tokens "
                     f"with 4,096 vocabulary entries and {base_vocab_data.stat().st_size // 2:,} with 10,000 entries.")
parts.extend((
    title("batch_size_experiment", "Batch size variations"),
    "I targeted 131,072 tokens per batch-size trial, rounded down to a whole batch. "
    "Larger batches got fewer optimizer updates. I also tested nearby sizes at the memory limit.",
    " ".join(f"Batch size {label} gave {last(name)}." for name, label in batch_runs if last(name)),
    curve(batch_runs, "tokens"),
    curve(batch_runs, "seconds"),
    batch_summary,
    title("generate", "Generate text"),
    r"Prompt: \texttt{Once upon a time}. The sample uses temperature 0.8 and top-$p$ 0.9.",
    sample("tinystories"),
    ("The final sample keeps Lily, her mom, and the toy car in focus and ends like a TinyStories story. "
     "It repeats that Lily played all day, and the note appears without being introduced. Compared with the shorter run, "
     "the extra training helped it stay on one story. Temperature and top-$p$ still affect how often it samples an odd detail."
     if (directory / "tinystories-generated.txt").exists() else ""),
    ("The step-2,000 sample keeps the same characters and tells a short story with a beginning and an ending. "
     "It still has a detail that doesn't fit: the cat barks. More training helped it keep track of the characters. "
     "Temperature and top-$p$ affect how often it samples an unlikely detail like that."
     if (directory / "tinystories-step2000-generated.txt").exists()
     and not (directory / "tinystories-generated.txt").exists() else ""),
    ("The step-500 sample reads like a short story and mostly sticks to Tim trying to find his ball. "
     "It repeats `looked and looked' and switches from looking for the ball to looking for the bird. "
     "Training longer can help with consistency. Temperature and top-$p$ affect how often the model samples an unlikely continuation."
     if (directory / "tinystories-step500-generated.txt").exists()
     and not (directory / "tinystories-step2000-generated.txt").exists()
     and not (directory / "tinystories-generated.txt").exists() else ""),
    ("In the pilot sample, the sentences mostly sound like a story, but the characters switch between "
     "the doctor, the tree, Max, and Tim with no consistent plot. The short training run affects how well the model "
     "can keep track of the story. Temperature and top-$p$ also affect how often it samples unusual continuations."
     if (directory / "tinystories-pilot-generated.txt").exists()
     and not (directory / "tinystories-step500-generated.txt").exists()
     and not (directory / "tinystories-generated.txt").exists() else ""),
    title("layer_norm_ablation", "Remove RMSNorm and train"),
    " ".join(f"{label} gave {last(name)}." for name, label in
             [("ablation-base", "Pre-norm"), ("no-norm", "No RMSNorm at the tuned rate"),
              ("no-norm-low", "No RMSNorm at the lower rate")] if last(name)),
    curve([("ablation-base", "Pre-norm"), ("no-norm", "No RMSNorm"), ("no-norm-low", "No RMSNorm, lower LR")]),
    compare("ablation-base", "no-norm", "Pre-norm", "No RMSNorm"),
    compare("no-norm", "no-norm-low", "No RMSNorm at the tuned rate", "No RMSNorm at the lower rate"),
    title("pre_norm_ablation", "Implement post-norm and train"),
    " ".join(f"{label} gave {last(name)}." for name, label in
             [("ablation-base", "Pre-norm"), ("post-norm", "Post-norm")] if last(name)),
    curve([("ablation-base", "Pre-norm"), ("post-norm", "Post-norm")]),
    compare("ablation-base", "post-norm", "Pre-norm", "Post-norm"),
    title("no_pos_emb", "Implement NoPE"),
    " ".join(f"{label} gave {last(name)}." for name, label in
             [("ablation-base", "RoPE"), ("nope", "NoPE")] if last(name)),
    curve([("ablation-base", "RoPE"), ("nope", "NoPE")]),
    compare("ablation-base", "nope", "RoPE", "NoPE"),
    title("swiglu_ablation", "SwiGLU vs. SiLU"),
    "I used width 1,344 for SwiGLU and 2,048 for SiLU, which gives approximately the same number of FFN parameters.",
    " ".join(f"{label} gave {last(name)}." for name, label in
             [("ablation-base", "SwiGLU"), ("silu", "SiLU")] if last(name)),
    curve([("ablation-base", "SwiGLU"), ("silu", "SiLU")]),
    compare("ablation-base", "silu", "SwiGLU", "SiLU"),
    title("main_experiment", "Experiment on OpenWebText"),
    "I used the same model and TinyStories tokenizer on both datasets so the losses use the same token units. "
    "I used the first 4,000 lines of OpenWebText for validation and sampled training windows from the following lines. "
    "The training pools contained 53,752,235 TinyStories tokens and 53,637,496 OpenWebText tokens. "
    "Each long run was set to process 40,960,000 sampled tokens.",
))
comparison = [("tinystories", "TinyStories"), ("openwebtext", "OpenWebText")] if last("openwebtext") else [
    ("tinystories-pilot", "TinyStories pilot"), ("openwebtext-pilot", "OpenWebText pilot")]
parts.extend((
    " ".join(f"{label} gave {last(name)}." for name, label in comparison if last(name)),
    curve(comparison),
    compare(comparison[0][0], comparison[1][0], "TinyStories", "OpenWebText"),
    "The corpora have different predictability. OpenWebText mixes topics and styles, "
    "which makes its next tokens harder to predict at the same model size and token budget.",
    r"Prompt: \texttt{The history of science}. The sample uses temperature 0.8 and top-$p$ 0.9.",
    sample("openwebtext"),
    ("The final OpenWebText sample resembles a news article at the sentence level, with dates, quotes, and named institutions. "
     "Across sentences it loses the topic, jumping from a film program to unrelated police reports, and repeats the title of the police commissioner. "
     "TinyStories has more predictable vocabulary and a more consistent narrative pattern, so the same training budget goes further there."
     if (directory / "openwebtext-generated.txt").exists() else ""),
    ("The pilot output sometimes looks like news prose, but it makes up fragments like `Adraelospayer' and "
     "loses the topic between sentences. The same short training budget is spread across more topics, styles, "
     "and rare words than in TinyStories, which was easier for this model to learn."
     if (directory / "openwebtext-pilot-generated.txt").exists()
     and not (directory / "openwebtext-generated.txt").exists() else ""),
))
writeup = root / "writeup.tex"
source = writeup.read_text()
if r"\usepackage{pgfplots}" not in source:
    source = source.replace(r"\usepackage{hyperref}", "\\usepackage{hyperref}\n\\usepackage{pgfplots}\n\\pgfplotsset{compat=1.18}")
start = "% BEGIN TRAINING EXPERIMENTS"
end = "% END TRAINING EXPERIMENTS"
head, separator, tail = source.partition(start)
if separator:
    source = head + tail.split(end, 1)[1].lstrip("\n")
section = start + "\n\n" + "\n\n".join(part for part in parts if part) + "\n\n" + end + "\n\n"
with NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as file:
    file.write(source.replace(r"\end{document}", section + r"\end{document}"))
    temporary = Path(file.name)
temporary.chmod(writeup.stat().st_mode & 0o777)
temporary.replace(writeup)
