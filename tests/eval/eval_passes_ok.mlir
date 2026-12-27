// RUN: %veriton-eval --passes=canonicalize --arg=0=7 %s | grep -q "DISAGREE_EQUAL"
module {
  tt.func public @test(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %r = arith.addi %x, %c0 : i32
    tt.return %r : i32
  }
}
