// Qwen2 tokenizer: NFC → regex pre-split → GPT-2 byte-level mapping → BPE merges.
// Reads the official tokenizer.json, so the ids match Hugging Face exactly.

interface TokenizerJson {
  model: { vocab: Record<string, number>; merges: (string | [string, string])[] };
  added_tokens: { id: number; content: string }[];
}

// The tokenizer.json pattern uses an inline (?i:...) group; this is the same set spelled out.
const SPLIT =
  /'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

/** GPT-2's reversible byte → printable-unicode table (space becomes 'Ġ', newline 'Ċ', …). */
function bytesToUnicode(): string[] {
  const bs: number[] = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n++);
    }
  }
  const table = new Array<string>(256);
  bs.forEach((b, i) => (table[b] = String.fromCodePoint(cs[i])));
  return table;
}

export class QwenTokenizer {
  private vocab: Map<string, number>;
  private idToToken: string[];
  private ranks = new Map<string, number>();
  private byteEnc = bytesToUnicode();
  private byteDec = new Map<string, number>();
  private cache = new Map<string, string[]>();
  readonly vocabSize: number;

  constructor(json: TokenizerJson) {
    this.vocab = new Map(Object.entries(json.model.vocab));
    for (const t of json.added_tokens) this.vocab.set(t.content, t.id);
    this.idToToken = [];
    for (const [tok, id] of this.vocab) this.idToToken[id] = tok;
    this.vocabSize = this.idToToken.length;
    json.model.merges.forEach((m, i) => {
      const pair = typeof m === 'string' ? m : m.join(' ');
      this.ranks.set(pair, i);
    });
    this.byteEnc.forEach((ch, b) => this.byteDec.set(ch, b));
  }

  private bpe(word: string): string[] {
    const hit = this.cache.get(word);
    if (hit) return hit;
    let parts = Array.from(word);
    while (parts.length > 1) {
      let best = -1;
      let bestRank = Infinity;
      for (let i = 0; i < parts.length - 1; i++) {
        const r = this.ranks.get(parts[i] + ' ' + parts[i + 1]);
        if (r !== undefined && r < bestRank) {
          bestRank = r;
          best = i;
        }
      }
      if (best < 0) break;
      const a = parts[best];
      const b = parts[best + 1];
      const next: string[] = [];
      for (let i = 0; i < parts.length; i++) {
        if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) {
          next.push(a + b);
          i++;
        } else next.push(parts[i]);
      }
      parts = next;
    }
    this.cache.set(word, parts);
    return parts;
  }

  encode(text: string): { ids: number[]; tokens: string[] } {
    const ids: number[] = [];
    const tokens: string[] = [];
    const enc = new TextEncoder();
    for (const m of text.normalize('NFC').matchAll(SPLIT)) {
      const mapped = Array.from(enc.encode(m[0]), (b) => this.byteEnc[b]).join('');
      for (const piece of this.bpe(mapped)) {
        const id = this.vocab.get(piece);
        if (id === undefined) continue; // cannot happen with a complete byte-level vocab
        ids.push(id);
        tokens.push(piece);
      }
    }
    return { ids, tokens };
  }

  /** Readable text of one token: byte-level symbols back to UTF-8 (' Paris'). */
  decodeToken(id: number): string {
    const tok = this.idToToken[id];
    if (tok === undefined) return `<${id}>`;
    const bytes = Array.from(tok, (ch) => this.byteDec.get(ch) ?? 63);
    return new TextDecoder().decode(new Uint8Array(bytes));
  }
}
