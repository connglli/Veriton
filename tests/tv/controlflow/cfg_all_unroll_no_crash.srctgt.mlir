// Verify an infinite multi-block CFG loop in @tgt exceeding --unroll (leaving
// tgtRets empty) returns UNKNOWN rather than crashing or proving vacuous Correct.
// RUN: not %veriton-tv --unroll=2 %s | grep -q "All defined executions exceed unroll bound"
module {
  tt.func @src(%x: i32) -> i32 {
    tt.return %x : i32
  }
  tt.func @tgt(%x: i32) -> i32 {
    cf.br ^loop
  ^loop:
    cf.br ^loop
  }
}
