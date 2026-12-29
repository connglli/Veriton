// Upstream Triton regression: python/test/unit/language/test_annotations.py / inline-hints
// Strengthening a callee parameter tt.divisibility attribute introduces UB at unaligned call sites.
// ERROR: Source is more defined than target
module {
  tt.func private @helper_s(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.addi %x, %c1 : i32
    tt.return %r : i32
  }

  tt.func private @helper_t(%x: i32 {tt.divisibility = 16 : i32}) -> i32 {
    %c1 = arith.constant 1 : i32
    %r = arith.addi %x, %c1 : i32
    tt.return %r : i32
  }

  tt.func public @src(%x: i32) -> i32 {
    %r = tt.call @helper_s(%x) : (i32) -> i32
    tt.return %r : i32
  }

  tt.func public @tgt(%x: i32) -> i32 {
    %r = tt.call @helper_t(%x) : (i32) -> i32
    tt.return %r : i32
  }
}
