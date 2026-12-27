// RUN: %veriton-exec --arg=0=2.5 --check-ub --check-poison %s | grep -q "Status: UB-free"
module {
  tt.func public @add_one(%x: f32) -> f32 {
    %c1 = arith.constant 1.0 : f32
    %r = arith.addf %x, %c1 : f32
    tt.return %r : f32
  }
}
