// Upstream Triton regression: test/Triton/canonicalize.mlir (@range_comparisons)
// tt.make_range {start = -4, end = 4} has negative elements whose unsigned values exceed 8;
// folding arith.cmpi ult, %r, 8 to dense<true> miscompiles lanes -4..-1.
// ERROR: Value mismatch
module {
  tt.func public @src() -> tensor<8xi1> {
    %r = tt.make_range {start = -4 : i32, end = 4 : i32} : tensor<8xi32>
    %c8 = arith.constant dense<8> : tensor<8xi32>
    %cmp = arith.cmpi ult, %r, %c8 : tensor<8xi32>
    tt.return %cmp : tensor<8xi1>
  }

  tt.func public @tgt() -> tensor<8xi1> {
    %t = arith.constant dense<true> : tensor<8xi1>
    tt.return %t : tensor<8xi1>
  }
}
