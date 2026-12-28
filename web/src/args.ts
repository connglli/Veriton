// Shell-style CLI argument tokenizer.

export interface ParseArgsResult {
  tokens: string[];
  error?: string;
}

/**
 * Split a CLI argument string into argv tokens supporting single/double quotes
 * and backslash escapes.
 */
export function parseArgString(input: string): ParseArgsResult {
  const tokens: string[] = [];
  let current = "";
  let inToken = false;
  let quote: "'" | '"' | null = null;

  for (let i = 0; i < input.length; i++) {
    const ch = input[i];

    if (quote === "'") {
      if (ch === "'") {
        quote = null;
      } else {
        current += ch;
      }
      continue;
    }

    if (quote === '"') {
      if (ch === '"') {
        quote = null;
      } else if (ch === "\\" && i + 1 < input.length) {
        const next = input[i + 1];
        if (next === '"' || next === "\\" || next === "$" || next === "`") {
          current += next;
          i++;
        } else {
          current += ch;
        }
      } else {
        current += ch;
      }
      continue;
    }

    if (/\s/.test(ch)) {
      if (inToken) {
        tokens.push(current);
        current = "";
        inToken = false;
      }
      continue;
    }

    inToken = true;
    if (ch === "'" || ch === '"') {
      quote = ch;
    } else if (ch === "\\" && i + 1 < input.length) {
      current += input[++i];
    } else {
      current += ch;
    }
  }

  if (quote !== null) {
    return { tokens: [], error: `Unterminated ${quote} quote in arguments.` };
  }
  if (inToken) {
    tokens.push(current);
  }
  return { tokens };
}
