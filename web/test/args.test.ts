import { describe, expect, test } from "bun:test";
import { parseArgString } from "../src/args";

describe("parseArgString", () => {
  test("splits flags and quoted values", () => {
    expect(parseArgString('--passes="builtin.module(canonicalize, cse)" --unroll=4')).toEqual({
      tokens: ["--passes=builtin.module(canonicalize, cse)", "--unroll=4"],
    });
  });

  test("handles single quotes and escapes", () => {
    expect(parseArgString("--arg=0='[1, 2, 3, 4]' --func=my\\ fn")).toEqual({
      tokens: ["--arg=0=[1, 2, 3, 4]", "--func=my fn"],
    });
  });

  test("reports unterminated quotes", () => {
    const res = parseArgString('--passes="canonicalize');
    expect(res.error).toBeDefined();
  });
});
