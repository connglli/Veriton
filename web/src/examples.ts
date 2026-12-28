// Curated Triton MLIR examples covering veriton-tv, veriton-exec, and veriton-eval.

export type ToolName = "veriton-tv" | "veriton-exec" | "veriton-eval";

export interface Example {
  id: string;
  label: string;
  tool: ToolName;
  args: string;
  src: string;
}

export const EXAMPLES: Example[] = [
  {
    id: "tv-add-comm",
    label: "TV: Tensor add commutativity (Verified)",
    tool: "veriton-tv",
    args: "",
    src: `module {
  tt.func @src(%x: tensor<4xi32>, %y: tensor<4xi32>) -> tensor<4xi32> {
    %r = arith.addi %x, %y : tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func @tgt(%x: tensor<4xi32>, %y: tensor<4xi32>) -> tensor<4xi32> {
    %r = arith.addi %y, %x : tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
}
`,
  },
  {
    id: "tv-shift-bug",
    label: "TV: Signed vs unsigned shift (Refuted)",
    tool: "veriton-tv",
    args: "",
    src: `module {
  tt.func @src(%x: i32, %s: i32) -> i32 {
    %r = arith.shrsi %x, %s : i32
    tt.return %r : i32
  }

  tt.func @tgt(%x: i32, %s: i32) -> i32 {
    %r = arith.shrui %x, %s : i32
    tt.return %r : i32
  }
}
`,
  },
  {
    id: "tv-nsw-poison",
    label: "TV: Unsound nsw flag addition (Refuted)",
    tool: "veriton-tv",
    args: "",
    src: `module {
  tt.func @src(%x: i32, %y: i32) -> i32 {
    %r = arith.addi %x, %y : i32
    tt.return %r : i32
  }

  tt.func @tgt(%x: i32, %y: i32) -> i32 {
    %r = arith.addi %x, %y overflow<nsw> : i32
    tt.return %r : i32
  }
}
`,
  },
  {
    id: "tv-passes-combine",
    label: "TV: Verify --passes=triton-combine",
    tool: "veriton-tv",
    args: "--passes=triton-combine --smt-stats",
    src: `module {
  tt.func @addptr_combine(%p: !tt.ptr<f32>, %a: i32, %b: i32) -> !tt.ptr<f32> {
    %p1 = tt.addptr %p, %a : !tt.ptr<f32>, i32
    %p2 = tt.addptr %p1, %b : !tt.ptr<f32>, i32
    tt.return %p2 : !tt.ptr<f32>
  }
}
`,
  },
  {
    id: "tv-axis-info",
    label: "TV: AxisInfo soundness (--check-axis-info)",
    tool: "veriton-tv",
    args: "--check-axis-info",
    src: `module {
  tt.func @aligned_range(%p: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<4x!tt.ptr<f32>> {
    %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %splat = tt.splat %p : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %ptrs = tt.addptr %splat, %r : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.return %ptrs : tensor<4x!tt.ptr<f32>>
  }
}
`,
  },
  {
    id: "tv-fp8-roundtrip",
    label: "TV: Bit-exact OCP FP8 E4M3FN cast (Verified)",
    tool: "veriton-tv",
    args: "",
    src: `module {
  tt.func @src(%x: f8E4M3FN) -> f8E4M3FN {
    %w = arith.extf %x : f8E4M3FN to f16
    %n = arith.truncf %w : f16 to f8E4M3FN
    tt.return %n : f8E4M3FN
  }

  tt.func @tgt(%x: f8E4M3FN) -> f8E4M3FN {
    tt.return %x : f8E4M3FN
  }
}
`,
  },
  {
    id: "exec-div-ub",
    label: "Exec: Find divsi UB witness (--check-ub)",
    tool: "veriton-exec",
    args: "--check-ub",
    src: `module {
  tt.func @signed_div(%a: i32, %b: i32) -> i32 {
    %q = arith.divsi %a, %b : i32
    tt.return %q : i32
  }
}
`,
  },
  {
    id: "eval-concrete",
    label: "Eval: Concrete evaluation (--eval --arg=...)",
    tool: "veriton-eval",
    args: "--eval --arg=0=42 --arg=1=7",
    src: `module {
  tt.func @compute(%a: i32, %b: i32) -> i32 {
    %sum = arith.addi %a, %b : i32
    %prod = arith.muli %sum, %b : i32
    tt.return %prod : i32
  }
}
`,
  },
];
