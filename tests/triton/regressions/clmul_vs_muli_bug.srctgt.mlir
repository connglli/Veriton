// Upstream Triton regression: python/test/unit/language/test_core.py (test_clmul)
// Replacing carry-less multiplication (tt.clmul) with integer multiply (arith.muli) fails on carries.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: i32, %y: i32) -> i32 {
    %r = tt.clmul %x, %y : i32
    tt.return %r : i32
  }

  tt.func public @tgt(%x: i32, %y: i32) -> i32 {
    %r = arith.muli %x, %y : i32
    tt.return %r : i32
  }
}
