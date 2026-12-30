// Verify FP8 E4M3FN tt.dot (16x16x16 splatted FP8 inputs -> FP32 accumulator)
// and global memory load with f8E4M3FN pointers via non-identical @src/@tgt
// (syntactic_fastpath=no) in both veriton-tv and veriton-eval.
// RUN: bash -c 'set -o pipefail; out=$(%veriton-tv --smt-stats %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "Transformation seems to be correct!" && echo "$out" | grep -q "syntactic_fastpath=no"'
// RUN: bash -c 'set -o pipefail; out=$(%veriton-eval --arg=0=0x10000 --arg=1=0x40 --mem=0x10000=38 %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "DISAGREE_EQUAL"'
module {
  tt.func public @src(%pa: !tt.ptr<f8E4M3FN>, %sb: f8E4M3FN) -> tensor<16x16xf32> {
    %sa = tt.load %pa : !tt.ptr<f8E4M3FN>
    %a = tt.splat %sa : f8E4M3FN -> tensor<16x16xf8E4M3FN>
    %b = tt.splat %sb : f8E4M3FN -> tensor<16x16xf8E4M3FN>
    %c0 = arith.constant dense<0.0> : tensor<16x16xf32>
    %d = tt.dot %a, %b, %c0, inputPrecision = ieee : tensor<16x16xf8E4M3FN> * tensor<16x16xf8E4M3FN> -> tensor<16x16xf32>
    tt.return %d : tensor<16x16xf32>
  }
  tt.func public @tgt(%pa: !tt.ptr<f8E4M3FN>, %sb: f8E4M3FN) -> tensor<16x16xf32> {
    %sa = tt.load %pa : !tt.ptr<f8E4M3FN>
    %a = tt.splat %sa : f8E4M3FN -> tensor<16x16xf8E4M3FN>
    %b = tt.splat %sb : f8E4M3FN -> tensor<16x16xf8E4M3FN>
    %c0 = arith.constant dense<0.0> : tensor<16x16xf32>
    %d = tt.dot %b, %a, %c0, inputPrecision = ieee : tensor<16x16xf8E4M3FN> * tensor<16x16xf8E4M3FN> -> tensor<16x16xf32>
    tt.return %d : tensor<16x16xf32>
  }
}
