// Verify veriton-eval and veriton-tv reject mismatched return types/sizes with
// exit code 2 without crashing or reporting DISAGREE_EQUAL.
// RUN: bash -c 'out=$(%veriton-eval --arg=0=1 %s 2>&1); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_ERROR: return 0 type mismatch"'
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "Return 0 type mismatch"'
module {
  tt.func @src(%x: i32) -> tensor<4xi32> {
    %r = tt.splat %x : i32 -> tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func @tgt(%x: i32) -> tensor<2xi32> {
    %r = tt.splat %x : i32 -> tensor<2xi32>
    tt.return %r : tensor<2xi32>
  }
}
