// Pass pipeline mode: canonicalize on a sound module verifies cleanly.
// PASSES: canonicalize
module {
  tt.func public @test(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %r = arith.addi %x, %c0 : i32
    tt.return %r : i32
  }
}
