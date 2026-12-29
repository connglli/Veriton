// External function declarations must be rejected cleanly instead of returning vacuous Correct or aborting.
// RUN: not %veriton-tv %s 2>&1 | grep -q "VERITON_ERROR:"
// RUN: not %veriton-tv --concrete-precheck %s 2>&1 | grep -q "VERITON_ERROR:"
// RUN: not %veriton-eval %s 2>&1 | grep -q "Cannot execute external function declaration"
module {
  tt.func public @src(%x: i32) -> i32 {
    tt.return %x : i32
  }

  tt.func private @tgt(i32) -> i32
}
