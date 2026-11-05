"""Standalone verification harness for the AutonomousBrain.

Run:  python test_brain.py            (add --ablate to compare against no rehearsal)

It checks, end to end:
  1. the dynamic tokenizer round-trips text and grows without renumbering ids,
  2. loss falls while learning stream 1 (a logic tutorial),
  3. the network + optimizer survive vocabulary growth when stream 2 (a recipe,
     containing never-seen characters) arrives,
  4. a checkpoint (brain_state.pt) restores bit-identical behaviour,
  5. text can be sampled from a prompt.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import tempfile
import time
from typing import Optional

import pytest
import torch

from core import AutonomousBrain
from memory import IntakeBuffer, TrainConfig, chunk_tokens
from network import BrainConfig, BrainNetwork
from tokenizer import DynamicTokenizer

LOGIC_TUTORIAL = """\
Logic Tutorial: Reasoning With If and Then

A statement is a sentence that is either true or false. "The sky is blue" is a statement.
"Close the door" is not a statement, because it cannot be true or false.

An implication has the form: if P then Q. We call P the premise and Q the conclusion.
Example: if it is raining, then the ground is wet.

Modus ponens: if P then Q is true, and P is true, so Q must be true.
Example: if it is raining then the ground is wet. It is raining. Therefore the ground is wet.

Modus tollens: if P then Q is true, and Q is false, so P must be false.
Example: if it is raining then the ground is wet. The ground is not wet. Therefore it is not raining.

A common mistake is affirming the consequent: if P then Q is true, and Q is true, so P is true.
This is invalid. The ground can be wet because a pipe burst, even though it is not raining.

Another mistake is denying the antecedent: if P then Q, and P is false, so Q is false.
This is also invalid, since Q may still be true for some other reason.

The word and requires both statements to be true. The word or requires at least one to be true.
The word not flips true into false and false into true.
To check an argument, assume every premise is true and ask whether the conclusion must be true.
If the conclusion could be false while all premises are true, the argument is invalid.
"""

RECIPE_PASSAGE = """\
Classic Tomato Soup (serves 4)

Ingredients: 2 tbsp olive oil, 1 diced onion, 3 cloves garlic, 1\u00bd cups vegetable stock,
one 800 g tin of whole tomatoes, 1 tsp sugar, salt and pepper, a handful of fresh basil.

Method: Heat the olive oil in a large pot over medium heat. Add the diced onion and cook
for 8 minutes until soft and golden. Stir in the garlic and cook for one minute more.
Pour in the tomatoes and the stock, add the sugar, then bring the soup to a gentle simmer.
Cook for 20 minutes, stirring now and then. Remove the pot from the heat and blend until smooth.
Season with salt and pepper, tear in the basil, and serve hot with crusty bread.

For a roasted version, heat the oven to 200\u00b0C and roast the tomatoes with the garlic for 30 minutes
before adding them to the pot. Stir in a splash of cream just before serving for a richer soup.
"""


@pytest.fixture(scope="session")
def device() -> Optional[str]:
    return None


@pytest.fixture(scope="session")
def epochs1() -> int:
    return 60


@pytest.fixture(scope="session")
def epochs2() -> int:
    return 60


class CheckFailed(AssertionError):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailed(message)
    print(f"  [ok] {message}")


def build_brain(replay_fraction: float, device: Optional[str]) -> AutonomousBrain:
    model_cfg = BrainConfig(d_model=128, n_heads=4, n_layers=4, block_size=128, dropout=0.1)
    train_cfg = TrainConfig(
        batch_size=8,
        replay_fraction=replay_fraction,
        replay_capacity=512,
        learning_rate=1.5e-3,
        min_learning_rate=1.5e-4,
        warmup_steps=10,
        cycle_steps=400,
        log_every=20,
    )
    return AutonomousBrain(model_cfg, train_cfg, device=device, seed=7)


def test_tokenizer() -> None:
    print("\n== Tokenizer ==")
    tok = DynamicTokenizer(max_merges_per_expand=32)
    base = tok.vocab_size
    probe = "if P then Q \u2192 caf\u00e9 \U0001F600"
    before = tok.encode(probe)
    check(tok.decode(before) == probe, "byte-level round trip works before any expansion")

    added = tok.expand_vocab(LOGIC_TUTORIAL + RECIPE_PASSAGE + probe)
    check(added > 0 and tok.vocab_size == base + added, f"expand_vocab appended {added} tokens")
    after = tok.encode(probe)
    check(tok.decode(after) == probe, "round trip still exact after expansion")
    check(len(after) < len(before), f"expanded vocab compresses the probe ({len(before)} -> {len(after)} tokens)")
    check(tok.decode(before) == probe, "ids issued before expansion still decode correctly")

    with tempfile.TemporaryDirectory(prefix="kain-tokenizer-test-") as tmp:
        vocab_path = os.path.join(tmp, "vocab.json")
        tok.save_vocab(vocab_path)
        clone = DynamicTokenizer()
        clone.load_vocab(vocab_path)
        check(clone.encode(probe) == after and clone.vocab_size == tok.vocab_size, "JSON save/load is lossless")



def test_network_internals() -> None:
    print("\n== Network internals ==")
    torch.manual_seed(0)
    base = dict(vocab_size=300, d_model=64, n_heads=4, n_layers=3, block_size=64, dropout=0.0)
    fused = BrainNetwork(BrainConfig(**base, fused_attention=True)).eval()
    manual = BrainNetwork(BrainConfig(**base, fused_attention=False)).eval()
    manual.load_state_dict(fused.state_dict())
    idx = torch.randint(3, 300, (2, 40))
    lf, _ = fused(idx)
    lm, _ = manual(idx)
    check(torch.allclose(lf, lm, atol=1e-4), "explicit lower-triangular mask == fused causal attention")

    # causality: changing a future token must not change earlier logits
    idx2 = idx.clone()
    idx2[:, 30] = (idx2[:, 30] + 1) % 300
    l2, _ = manual(idx2)
    check(torch.allclose(lm[:, :30], l2[:, :30], atol=1e-5), "future tokens cannot influence earlier positions")

    for name, net in (("manual", manual), ("fused", fused)):
        full, _ = net(idx)
        logits, past = net.forward_cached(idx[:, :25])
        pieces = [logits]
        for t in range(25, 40):
            step_logits, past = net.forward_cached(idx[:, t:t + 1], past)
            pieces.append(step_logits)
        cached = torch.cat(pieces, dim=1)
        check(torch.allclose(full, cached, atol=1e-4), f"KV-cache decoding matches full recompute ({name} path)")

    before = fused.tok_emb.weight.detach().clone()
    fused.resize_token_embeddings(310, parents={300: (3, 4), 301: (300, 5)})
    check(fused.vocab_size == 310 and fused.head.weight is fused.tok_emb.weight, "embedding grew and stays tied to the output head")
    check(torch.equal(fused.tok_emb.weight[:300], before), "existing token embeddings untouched by growth")
    expected = 0.5 * (before[3] + before[4])
    check(torch.allclose(fused.tok_emb.weight[300], expected, atol=0.05), "merged-token embedding initialised from its parts")

    ckpt = BrainNetwork(BrainConfig(**base, grad_checkpoint=True))
    ckpt.train()
    _, loss = ckpt(idx, idx)
    loss.backward()
    check(all(p.grad is not None for p in ckpt.parameters()), "gradient checkpointing backpropagates to every parameter")

    for preset in ("tiny", "small"):
        cfg = BrainConfig.preset(preset, vocab_size=1000)
        check(BrainNetwork(cfg).num_parameters() == cfg.estimate_parameters(), f"parameter estimator exact for preset '{preset}'")
    for preset in ("base", "large", "xl"):
        print(f"  preset {preset:<5}: ~{BrainConfig.preset(preset).estimate_parameters(32768) / 1e6:,.0f} M parameters at 32k vocab")


def test_scale_features(device: Optional[str]) -> None:
    print("\n== Scale features ==")
    # --- fast BPE on a ~1.5 MB synthetic Zipfian corpus
    rng = random.Random(0)
    syll = ["ka", "to", "mi", "re", "su", "ne", "lo", "pa", "di", "vu", "an", "el", "or", "is", "ut", "ex"]
    lexicon = ["".join(rng.choice(syll) for _ in range(rng.randint(1, 4))) for _ in range(6000)]
    weights = [1.0 / (i + 1) for i in range(len(lexicon))]
    corpus = " ".join(rng.choices(lexicon, weights=weights, k=250_000))
    tok = DynamicTokenizer(max_vocab_size=8000, min_pair_freq=3)
    started = time.perf_counter()
    added = tok.expand_vocab(corpus, max_new_merges=3000)
    elapsed = time.perf_counter() - started
    sample = corpus[:20000]
    check(tok.decode(tok.encode(sample)) == sample, "round trip exact after learning thousands of merges")
    ratio = len(tok.encode(sample)) / len(sample.encode())
    check(added >= 2000 and ratio < 0.6, f"learned {added} merges on {len(corpus)/1e6:.1f} MB in {elapsed:.1f}s (tokens/byte {ratio:.2f})")
    check(elapsed < 120, "incremental BPE learner is fast enough for large samples")

    # --- gradient accumulation, streaming files, bootstrap, autosave
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "logic"))
        os.makedirs(os.path.join(tmp, "cooking"))
        with open(os.path.join(tmp, "logic", "a.txt"), "w", encoding="utf-8") as fh:
            fh.write(LOGIC_TUTORIAL * 6)
        with open(os.path.join(tmp, "cooking", "b.txt"), "w", encoding="utf-8") as fh:
            fh.write(RECIPE_PASSAGE * 6)
        ckpt_path = os.path.join(tmp, "auto.pt")

        brain = AutonomousBrain.from_preset("tiny", device=device, seed=3, grad_accum_steps=2, log_every=1000)
        added_vocab = brain.bootstrap_tokenizer(
            [LOGIC_TUTORIAL * 6, RECIPE_PASSAGE * 6], target_vocab_size=700
        )
        check(brain.model.vocab_size == brain.tokenizer.vocab_size and added_vocab > 100, f"bootstrap_tokenizer pre-grew the vocabulary to {brain.model.vocab_size}")
        report = brain.feed_files(
            [tmp], domain=lambda path: os.path.basename(os.path.dirname(path)), epochs=3,
            chunk_chars=2000, checkpoint_path=ckpt_path, checkpoint_every=2,
        )
        check(report.steps > 0 and report.skipped_steps == 0, f"feed_files trained {report.steps} updates over 2 files in chunks")
        check(report.tail_mean() < report.head_mean(), f"streaming loss fell ({report.head_mean():.3f} -> {report.tail_mean():.3f})")
        check(os.path.exists(ckpt_path), "periodic autosave checkpoint written")
        check(set(brain.replay.domains()) == {"logic", "cooking"}, "replay memory tagged by source folder")
        first = brain.history[0]
        check(first.n_fresh > 0, "accumulated micro-batches reported")
        bos_count = sum(1 for w in brain.replay._windows for t in w.tolist() if t == 1)  # type: ignore[attr-defined]
        check(bos_count <= 2 * 3, f"<bos> appears once per source document, not per chunk (found {bos_count})")
        resumed = AutonomousBrain.from_checkpoint(ckpt_path, device=device)
        more = resumed.feed_text(LOGIC_TUTORIAL, epochs=1, domain="logic")
        check(more.steps > 0 and more.skipped_steps == 0, "autosaved checkpoint resumes and trains")


def moving_down(report_losses: list, k: int = 5) -> bool:
    return len(report_losses) >= 2 * k and sum(report_losses[-k:]) / k < 0.8 * sum(report_losses[:k]) / k


def run_stream_experiment(replay_fraction: float, device: Optional[str], epochs1: int, epochs2: int, quiet: bool) -> float:
    """Returns the loss on the logic tutorial after also learning the recipe."""
    brain = build_brain(replay_fraction, device)
    brain.feed_text(LOGIC_TUTORIAL, epochs=epochs1, domain="logic")
    brain.feed_text(RECIPE_PASSAGE, epochs=epochs2, domain="recipe")
    loss = brain.evaluate_loss(LOGIC_TUTORIAL)
    if not quiet:
        print(f"  replay_fraction={replay_fraction:.1f}: logic loss after recipe = {loss:.4f}")
    return loss


def test_brain(device: Optional[str], epochs1: int, epochs2: int) -> None:
    print("\n== Brain: sequential streams ==")
    brain = build_brain(0.3, device)
    print(f"  device={brain.device}, parameters={brain.model.num_parameters():,}, vocab={brain.tokenizer.vocab_size}")

    untrained = brain.evaluate_loss(LOGIC_TUTORIAL)
    print(f"  untrained loss on logic text: {untrained:.4f} (uniform guess = {torch.log(torch.tensor(float(brain.model.vocab_size))).item():.4f})")

    print("\n-- Stream 1: logic tutorial --")
    r1 = brain.feed_text(LOGIC_TUTORIAL, epochs=epochs1, domain="logic")
    print(f"  steps={r1.steps}, vocab +{r1.vocab_added}, loss {r1.head_mean():.4f} -> {r1.tail_mean():.4f}")
    check(r1.skipped_steps == 0, "no skipped (non-finite) steps in stream 1")
    check(moving_down(r1.losses), "training loss decreased substantially across stream 1")
    logic_after_1 = brain.evaluate_loss(LOGIC_TUTORIAL)
    check(logic_after_1 < untrained, f"logic loss improved ({untrained:.3f} -> {logic_after_1:.3f})")

    print("\n-- Stream 2: recipe (introduces new characters) --")
    vocab_before = brain.model.vocab_size
    r2 = brain.feed_text(RECIPE_PASSAGE, epochs=epochs2, domain="recipe")
    print(f"  steps={r2.steps}, vocab {vocab_before} -> {brain.model.vocab_size}, loss {r2.head_mean():.4f} -> {r2.tail_mean():.4f}")
    check(brain.model.vocab_size == brain.tokenizer.vocab_size, "network vocabulary tracks the tokenizer")
    check(r2.vocab_added > 0, "vocabulary expanded mid-training without a restart")
    check(r2.skipped_steps == 0, "no skipped steps after vocabulary growth")
    check(moving_down(r2.losses), "training loss decreased substantially across stream 2")
    replayed = sum(m.n_replay for m in brain.history if m.domain == "recipe")
    check(replayed > 0, f"stream 2 batches contained rehearsal data ({replayed} replayed windows)")
    logic_after_2 = brain.evaluate_loss(LOGIC_TUTORIAL)
    print(f"  logic loss after recipe: {logic_after_2:.4f} (was {logic_after_1:.4f} before recipe)")
    check(logic_after_2 < untrained, "stream-1 knowledge is still far better than untrained")
    check(logic_after_2 < max(1.0, logic_after_1 * 12),
          "cross-domain loss drift stays bounded after vocabulary growth")
    check(set(brain.replay.domains()) == {"logic", "recipe"}, f"replay memory holds both domains {brain.replay.domains()}")
    current_windows = set()
    for text, _domain, add_bos, add_eos in brain._replay_sources:
        ids = brain.tokenizer.encode(text, add_bos=add_bos, add_eos=add_eos)
        current_windows.update(tuple(int(token) for token in window.tolist()) for window in chunk_tokens(
            ids, brain.model.config.block_size, brain._stride()))
    check(all(tuple(int(token) for token in window.tolist()) in current_windows
               for window in brain.replay._windows),
          "replay windows use the current tokenizer after online vocabulary growth")

    print("\n-- Checkpoint --")
    with tempfile.TemporaryDirectory(prefix="kain-test-") as tmp:
        checkpoint = os.path.join(tmp, "brain_state.pt")
        brain.save_checkpoint(checkpoint)
        greedy_before = brain.generate("Modus ponens:", max_new_tokens=60, temperature=0.0)
        loss_before = brain.evaluate_loss(RECIPE_PASSAGE)

        restored = AutonomousBrain.from_checkpoint(checkpoint, device=device)
        greedy_after = restored.generate("Modus ponens:", max_new_tokens=60, temperature=0.0)
        check(list(restored._replay_sources) == list(brain._replay_sources), "replay source archive restored")
        check(restored.tokenizer.vocab_size == brain.tokenizer.vocab_size, "tokenizer restored")
        check(len(restored.replay) == len(brain.replay) and restored.replay.n_seen == brain.replay.n_seen, "replay memory restored")
        check(restored.global_step == brain.global_step, "optimizer/scheduler step counter restored")
        check(greedy_after == greedy_before, "greedy generation identical after reload")
        check(abs(restored.evaluate_loss(RECIPE_PASSAGE) - loss_before) < 1e-5, "evaluation loss identical after reload")
    more = restored.feed_text(RECIPE_PASSAGE, epochs=1, domain="recipe")
    check(more.steps > 0 and more.skipped_steps == 0, "restored brain keeps learning")

    print("\n-- Intake buffer (interface for future headless-browser eyes) --")
    intake = IntakeBuffer(max_items=8)
    intake.push(LOGIC_TUTORIAL[:400], domain="logic", source="test://page-1")
    intake.push(RECIPE_PASSAGE[:400], domain="recipe", source="test://page-2")
    reports = restored.consume_intake(intake)
    check(len(reports) == 2 and len(intake) == 0, "consume_intake drained and learned from queued pages")

    print("\n-- Generated samples --")
    for prompt in ("Modus ponens:", "Heat the olive oil", "A statement is"):
        sample = brain.generate(prompt, max_new_tokens=120, temperature=0.7, top_k=20)
        print(f"  prompt: {prompt!r}\n  output: {sample!r}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the AutonomousBrain end to end.")
    parser.add_argument("--device", default=None, help="cpu / cuda (default: auto)")
    parser.add_argument("--epochs1", type=int, default=60, help="epochs on the logic stream")
    parser.add_argument("--epochs2", type=int, default=60, help="epochs on the recipe stream")
    parser.add_argument("--ablate", action="store_true", help="also train a no-rehearsal control and compare forgetting")
    parser.add_argument("--verbose", action="store_true", help="log every training step interval")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(message)s")

    try:
        test_tokenizer()
        test_network_internals()
        test_scale_features(args.device)
        test_brain(args.device, args.epochs1, args.epochs2)
        if args.ablate:
            print("\n== Ablation: effect of rehearsal on forgetting ==")
            with_replay = run_stream_experiment(0.3, args.device, args.epochs1, args.epochs2, quiet=False)
            without = run_stream_experiment(0.0, args.device, args.epochs1, args.epochs2, quiet=False)
            verdict = "rehearsal retained more" if with_replay < without else "no benefit measured at this scale"
            print(f"  -> {verdict} (lower is better)")
    except CheckFailed as exc:
        print(f"\nFAILED: {exc}")
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
