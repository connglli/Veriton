// Lightweight MLIR / Triton syntax highlighter (zero external runtime deps).

const ESCAPE_MAP: Record<string, string> = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
};

function escapeHtml(text: string): string {
  return text.replace(/[&<>]/g, (ch) => ESCAPE_MAP[ch] ?? ch);
}

const KEYWORDS = new Set([
  "module",
  "attributes",
  "loc",
  "dense",
  "sparse",
  "true",
  "false",
  "to",
  "step",
  "iter_args",
  "else",
  "private",
  "public",
  "nested",
  "fastmath",
  "overflow",
  "none",
  "nsw",
  "nuw",
  "exact",
]);

const SCALAR_TYPE_RE =
  /^(?:index|bf16|f16|f32|f64|f8E4M3FN|f8E5M2|f8E4M3FNUZ|f8E5M2FNUZ|i\d+|si\d+|ui\d+|tensor|memref|vector)$/;

// Single-pass lexical regex for MLIR / Triton syntax.
const TOKEN_RE =
  /(\/\/[^\n]*)|("(?:\\.|[^"\\])*")|(@[A-Za-z_$.-][A-Za-z0-9_$.-]*)|(%[A-Za-z0-9_$.#-]+)|(\^[A-Za-z0-9_$.-]+)|(![A-Za-z_][A-Za-z0-9_$.]*)|(\#[A-Za-z_][A-Za-z0-9_$.]*)|(\b[a-z][a-z0-9_]*\.[a-zA-Z0-9_.]+)|(\b0[xX][0-9a-fA-F]+\b|\b-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)|(\b[A-Za-z_][A-Za-z0-9_]*\b)/g;

/** Highlight a Triton MLIR source string into safe HTML spans. */
export function highlightMlir(source: string): string {
  let out = "";
  let lastIndex = 0;

  for (const match of source.matchAll(TOKEN_RE)) {
    const idx = match.index ?? 0;
    if (idx > lastIndex) {
      out += escapeHtml(source.slice(lastIndex, idx));
    }

    const raw = match[0];
    const escaped = escapeHtml(raw);

    if (match[1]) {
      out += `<span class="tok-comment">${escaped}</span>`;
    } else if (match[2]) {
      out += `<span class="tok-string">${escaped}</span>`;
    } else if (match[3]) {
      out += `<span class="tok-symbol">${escaped}</span>`;
    } else if (match[4]) {
      out += `<span class="tok-ssa">${escaped}</span>`;
    } else if (match[5]) {
      out += `<span class="tok-block">${escaped}</span>`;
    } else if (match[6]) {
      out += `<span class="tok-type">${escaped}</span>`;
    } else if (match[7]) {
      out += `<span class="tok-attr">${escaped}</span>`;
    } else if (match[8]) {
      out += `<span class="tok-op">${escaped}</span>`;
    } else if (match[9]) {
      out += `<span class="tok-number">${escaped}</span>`;
    } else if (match[10]) {
      if (SCALAR_TYPE_RE.test(raw)) {
        out += `<span class="tok-type">${escaped}</span>`;
      } else if (KEYWORDS.has(raw)) {
        out += `<span class="tok-kw">${escaped}</span>`;
      } else {
        out += escaped;
      }
    } else {
      out += escaped;
    }

    lastIndex = idx + raw.length;
  }

  if (lastIndex < source.length) {
    out += escapeHtml(source.slice(lastIndex));
  }

  // Keep a trailing space on an empty final line so overlay height matches textarea.
  if (source.endsWith("\n")) {
    out += " ";
  }
  return out;
}
