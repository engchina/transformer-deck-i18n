# transformer-deck-i18n — Design brief

A browser learning game that teaches how a decoder-only transformer computes one forward pass,
based on the material of <https://bingbuilds.com/AttentionBasedTransformer>
("A transformer, from the inside": a walkthrough of a Qwen2.5-0.5B-style forward pass;
companion repo github.com/BingWangEd/AttentionBasedTransformer).

- UI languages: **English (default)**, 中文, 日本語 — switch in the top bar, remember the choice
  (localStorage wrapped in try/catch).
- The original slide-by-slide format is slow to learn from; this project turns it into missions
  with stages, challenges and a score.

## Content and licensing

- The original site shows no license, and this repo is public: write every explanation in our own
  words. Do not copy or translate the original text verbatim.
- Keep a credit line in the UI footer and the README:
  "Inspired by bingbuilds.com/AttentionBasedTransformer — independent rewrite".
- Do not add a LICENSE file without asking the owner.

## UI style

Same look as the owner's private air-combat visualizer (a dark tactical HUD). Use it as a style
reference only and copy no code from it:

- Stack: React 19 + TypeScript + Vite 6 + Tailwind 4 (`@tailwindcss/vite`) + three 0.176 + lucide-react.
- Colors: background `#030712`, text `#e2e8f0`.
- Glass panels: `rgba(7,13,25,.84)` background, `backdrop-filter: blur(12px)`, 1px border
  `rgba(56,189,248,.16)`, deep shadow.
- Numbers: monospace with tabular figures.
- Accent colors: sky = positive, rose = negative, amber = attention / highlight, emerald = HIT.
- Layout:
  - top scoreboard bar: brand, mission n/N, hits/shots, accuracy, score, clock, language toggle, reset
  - left panel: mission list with solved marks, and the briefing
  - center: Three.js viewport with HUD overlays (stage caption, mission tag, key hints)
  - right panel (telemetry): tensor shape badge, code snippet, heatmap, top-k list, temperature slider
  - bottom transport bar: previous / play / next stage, stage pips, Challenge button
- Responsive: panels stack below the `lg` breakpoint, with no horizontal scroll at phone width.

## Toy model

A real toy decoder, computed in the browser in TypeScript, so every number shown is genuine.

- Vocabulary: about 22 words: `<unk> the capital of france is paris london berlin rome city a river bank money i sat on put in my .`
- Architecture: d = 8, 2 heads (head dim 4), 2 layers, FFN 8 → 32 → 8 with ReLU, RMSNorm pre-norm,
  RoPE on q/k, causal mask, tied output embedding (Qwen2.5-0.5B ties them too).
- Weights: from a seeded PRNG. They are untrained, and the UI must say so: training is what makes
  " Paris" win.
- Trace kept for display: x0; per layer q/k/v, raw scores, masked scores, softmax probs per head,
  attnOut, afterAttn, ffnIn, ffnOut, afterFfn; final norm, logits, probs.

## 3D scene

- The residual stream is a grid of bars: x = token position, z = channel, height = value,
  sky/rose by sign. Token labels are CSS2D objects. Bars animate between stages, and the camera
  uses OrbitControls.
- Attention is drawn as amber arcs between token columns, with opacity equal to the weight.
- The same component also shows:
  - the 22 × 8 embedding table, with the prompt's rows glowing
  - a single row of vocabulary logits or probabilities

## Missions

Each mission has a few stages (step with ← →), then a 4-option challenge (keys 1–4).
First-try correct is a HIT. A wrong answer is a MISS: show the explanation and allow a retry.

1. **Which token comes next?** The model outputs a distribution over the whole vocabulary.
   Use illustrative trained-model numbers, labelled as illustrative.
2. **Text → token IDs.** The toy tokenizer gives 5 tokens. Real Qwen2.5 has 151,936 sub-word
   tokens, and " Paris" carries its leading space.
3. **The embedding table is a lookup.** `h0 = embed[ids]`. The vector is a row, not a column.
4. **hidden_size is the width of the stream.** 5 × 8 in the toy, 5 × 896 in Qwen. The width stays
   the same through every layer.
5. **Same word, same vector — until context.** "bank" in "i sat on the river bank" and in
   "i put money in my bank": cosine 1.000 after the lookup, then computed values after layer 1 and 2.
6. **Attention: who reads whom.** q·kᵀ/√d → causal mask (−∞) → softmax (rows sum to 1) → @v →
   concat heads → Wo.
7. **The FFN thinks alone.** It works row by row: the FFN on one row alone equals the FFN on the
   whole batch. Show the computed max difference.
8. **Nothing passes through a layer.** `x = x + attn(norm(x)); x = x + ffn(norm(x))`.
9. **Logits → softmax**, with a temperature slider. Challenge: softmax([2, 1, 0])[0] ≈ 0.665.
10. **Two jobs, twenty-four times.** embed → [attn → FFN] × layers → norm → logits.
    Qwen2.5-0.5B has 24 layers.

## Scoring

The scoring is a nod to the owner's air-combat contest.

- Score = 0.6 × fraction of missions solved + 0.3 × first-try accuracy + 0.1 × time point.
- Time point: full 0.1 if total time ≤ 900 s, otherwise 0.1 × (2 − t/900), with a floor of 0.
- The top bar shows hits / shots, accuracy %, and a clock.
- Progress is persisted, and there is a reset button.

## i18n

All UI strings and mission texts live in typed `en` / `zh` / `ja` dictionaries. Mission texts are:
title, briefing paragraphs, stage captions with `{var}` placeholders filled from the model,
question, options, explanation. A missing key falls back to English.

## Build and deploy

- Set vite `base: './'` so the build can later be served from GitHub Pages.
- README in English, with short 中文 and 日本語 sections.
- Done when:
  - `npm run build` passes with no TypeScript errors
  - the dev server runs
  - every mission has been checked in all three languages
