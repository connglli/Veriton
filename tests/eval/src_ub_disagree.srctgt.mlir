// RUN: bash -c '%veriton-eval --arg=0=1 --arg=1=0 %s >/dev/null 2>&1; test $? -eq 3'
module {
  tt.func public @src(%a: i32, %b: i32) -> i32 {
    %q = arith.divsi %a, %b : i32
    tt.return %q : i32
  }
  tt.func public @tgt(%a: i32, %b: i32) -> i32 {
    %z = arith.constant 0 : i32
    tt.return %z : i32
  }
}
