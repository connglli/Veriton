// Verify strengthening callee parameter tt.divisibility at a tt.call site is
// caught as target UB in both veriton-tv and veriton-eval.
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "target triggered UB"'
// RUN: bash -c 'out=$(%veriton-eval --arg=0=3 %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "CONFIRMED_UB"'
module {
  tt.func private @callee_src(%x: i32) -> i32 {
    tt.return %x : i32
  }
  tt.func private @callee_tgt(%x: i32 {tt.divisibility = 16 : i32}) -> i32 {
    tt.return %x : i32
  }
  tt.func @src(%x: i32) -> i32 {
    %r = tt.call @callee_src(%x) : (i32) -> i32
    tt.return %r : i32
  }
  tt.func @tgt(%x: i32) -> i32 {
    %r = tt.call @callee_tgt(%x) : (i32) -> i32
    tt.return %r : i32
  }
}
