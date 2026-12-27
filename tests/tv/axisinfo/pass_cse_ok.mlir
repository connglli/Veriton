// Sound pass pipeline: builtin.module(...) wrapper stripping works cleanly.
// PASSES: builtin.module(cse,canonicalize)
module {
  tt.func public @test(%a: i32, %b: i32) -> i32 {
    %x = arith.addi %a, %b : i32
    %y = arith.addi %a, %b : i32
    %z = arith.subi %x, %y : i32
    tt.return %z : i32
  }
}
