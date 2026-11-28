# Transformer Deck

A browser learning game about what happens inside **one forward pass** of a decoder-only transformer
(Qwen2.5-0.5B style). It has ten missions. Each one has a few stages you step through, then a 4-option
challenge. A real toy model computes every number on screen, right in your browser.

UI languages: English (default), 中文, 日本語.

> Inspired by bingbuilds.com/AttentionBasedTransformer — independent rewrite

## Run

```bash
npm install
npm run dev      # dev server
npm run build    # type-check + production build into dist/
npm run check    # renders every mission stage in en / zh / ja and checks the texts
```

`vite.config.ts` sets `base: './'`, so you can serve `dist/` from any sub-path (for example GitHub Pages).

## How to play

- **← →** step through stages · **Space** play/pause · **C** open the challenge · **1–4** answer · **Esc** close
- **Read aloud** in all three languages, through the browser's built-in speech (Web Speech API). Use the speaker button
  next to a caption, the briefing or a challenge, or press **V**. **Narrate** reads every stage aloud automatically;
  while playing, the next stage starts when the reading ends. The page picks the most natural installed voice per
  language (for example Microsoft "Online (Natural)" voices on Windows / Edge).
- Getting it right on the first try is a **HIT**. A wrong first answer is a **MISS**: you see the explanation and can try again.
- **Score** = 0.6 × fraction of missions solved + 0.3 × first-try accuracy (hits / shots) + 0.1 × time point.
  The time point is the full 0.1 if you finish in 900 s or less. After that it is 0.1 × (2 − t/900), never below 0.
  It is awarded once every mission is solved.
- Progress, score, clock and language are saved in `localStorage`. **Reset** clears them.

## Real Qwen2.5-0.5B lab

Switch the top bar from **Toy** to **Real Qwen** to run the real model in the browser: the official
`Qwen/Qwen2.5-0.5B` weights (988 MB of BF16 safetensors) and tokenizer, all 24 layers, nothing on a server.
The first load downloads the files from Hugging Face after a confirmation and keeps them in the browser's Cache
Storage; later loads read from the cache.

One forward pass (`src/qwen/forward.ts`) is shared by **two code paths** that differ only in how the matrix
multiplications run:

| Path | File | How |
| --- | --- | --- |
| GPU | `src/qwen/gpu.ts` | WebGPU compute shader, BF16 weights unpacked in the shader, float32 sums |
| CPU | `src/qwen/cpu.ts` | TypeScript in a Web Worker, each BF16 row widened once and reused for every token |

Both run inside a Web Worker (`src/qwen/worker.ts`), so the page stays responsive. Without WebGPU, only the CPU
path is offered. The tokenizer (`src/qwen/tokenizer.ts`) is a byte-level BPE built from `tokenizer.json`.
It produces the same ids as Hugging Face: "The capital of France is" → `[785, 6722, 315, 9625, 374]`.

Checked on an RTX 2070 SUPER with Chrome:

- The top next token is " Paris" with logit 17.843 and probability 31.6%. This matches the reference Hugging Face run.
- One 5-token pass took about 0.65 s on the GPU path and 3.8 s on the CPU path.
- The largest logit difference between the two paths was 3e-5.

The lab has eight stages:

1. tokens
2. the stream layer by layer
3. any attention head of any layer
4. how each token's vector grows
5. the FFN row check
6. next-token probabilities with temperature
7. the two "bank" sentences measured across all 24 layers
8. GPU vs CPU

A desktop browser with about 3 GB of free memory is recommended.

## The toy model

`src/model/model.ts`: 22-word vocabulary, d = 8, 2 heads × 4 dims, 2 layers, FFN 8 → 32 → 8 (ReLU),
RMSNorm pre-norm, RoPE on q/k, causal mask, and an output head tied to the embedding table.
The weights come from a seeded PRNG (seed 42). They are **untrained**, so the model's predictions are
nonsense. Training is what would make "paris" win. Where a mission quotes the real Qwen2.5-0.5B
(for example " Paris" at 31.6%, or the prompt's token IDs), the numbers come from the original deck's
real run, and the UI marks them as such.

## Project layout

```
src/model/      math helpers + the toy transformer (forward pass with full trace)
src/qwen/       real Qwen2.5-0.5B: tokenizer, weights/cache, shared forward pass, GPU and CPU backends, worker
src/lab/        stages of the real-model lab
src/speech/     read-aloud (Web Speech API)
src/missions/   which tensors each stage shows and which numbers fill the captions
src/i18n/       typed en / zh / ja dictionaries (missing keys fall back to English)
src/scene/      Three.js bar-grid scene (residual stream, embedding table, vocab row, attention arcs)
src/components/ React UI: top bar, mission panel, telemetry, transport bar, challenge
scripts/        check-missions.ts (npm run check)
```

Stack: React 19, TypeScript, Vite 6, Tailwind 4, three 0.176, lucide-react.

Colors follow the original deck's palette: ink `#07151F`, paper `#E8F1F3`, attention `#F5A742`, FFN `#4FD6B0`, and a blueprint grid background. They are defined once in `src/index.css`, by remapping Tailwind's color names onto that palette.

## License

[MIT](LICENSE) © 2026 engchina. The explanations are an independent rewrite. They do not copy text from
bingbuilds.com/AttentionBasedTransformer, which this project only credits as its inspiration.

---

## 中文

这是一个浏览器学习游戏，讲解仅解码器 Transformer（Qwen2.5-0.5B 风格）**一次前向传播**的内部过程。共 10 个任务。每个任务先分步讲解，再做一道四选一挑战。屏幕上的每个数字都由浏览器里实际运行的玩具模型算出。它的权重未经训练，所以预测没有意义。
运行：`npm install`，然后 `npm run dev`。操作键：← → 切换步骤，空格播放，C 打开挑战，1–4 作答。首次答对计为“命中”。采用 MIT 许可证，见 [LICENSE](LICENSE)。
顶栏切换到“真实 Qwen”后，可以在浏览器里运行真实的 Qwen2.5-0.5B（首次需下载约 988 MB 权重，之后从缓存读取），并在 GPU（WebGPU）和 CPU 两条代码路径之间切换、对比。

## 日本語

デコーダーのみの Transformer（Qwen2.5-0.5B 風）の **1 回の順伝播** の中身を学ぶブラウザゲームです。ミッションは全 10 個。各ミッションはステージを順に見てから、4 択チャレンジに答えます。画面の数字はすべて、ブラウザ内で動くトイモデルが実際に計算したものです。重みは未学習なので、予測に意味はありません。
起動：`npm install` のあと `npm run dev`。操作：← → でステージ、Space で再生、C でチャレンジ、1–4 で回答。初回正解が HIT です。ライセンスは MIT です（[LICENSE](LICENSE) を参照）。
上部で「実際の Qwen」に切り替えると、実際の Qwen2.5-0.5B をブラウザ内で実行できます（初回のみ約 988 MB の重みをダウンロードし、以降はキャッシュから読み込み）。GPU（WebGPU）と CPU の 2 つのコードパスを切り替えて比べられます。
