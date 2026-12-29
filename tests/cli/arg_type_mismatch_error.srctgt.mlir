// Verify mismatched argument types between @src and @tgt report a clean error
// rather than asserting or crashing in SMT or Eval.
// RUN: not %veriton-tv %s | grep -q "Argument 0 type mismatch"
// RUN: bash -c 'out=$(%veriton-eval --arg=0=1 %s 2>&1); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_ERROR: argument 0 type mismatch"'
module {
  tt.func @src(%x: i32) -> i32 {
    tt.return %x : i32
  }

  tt.func @tgt(%x: f32) -> i32 {
    %c0 = arith.constant 0 : i32
    tt.return %c0 : i32
  }
}
