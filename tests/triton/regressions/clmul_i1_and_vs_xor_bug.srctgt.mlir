// Upstream Triton regression: python/test/unit/language/test_core.py (test_clmul_edge_cases bool)
// Carry-less multiply on i1 is logical AND, not XOR.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: i1, %y: i1) -> i1 {
    %r = tt.clmul %x, %y : i1
    tt.return %r : i1
  }

  tt.func public @tgt(%x: i1, %y: i1) -> i1 {
    %r = arith.xori %x, %y : i1
    tt.return %r : i1
  }
}
