// Cross-check IEEE minnumf/maxnumf/minimumf/maximumf on symbolic f16 inputs.
// TEST-ARGS: --check-ub --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: unreachable
module {
  tt.func public @minmax_ops(%a: f16, %b: f16) -> (f16, f16, f16, f16) {
    %r0 = arith.minnumf %a, %b : f16
    %r1 = arith.maxnumf %a, %b : f16
    %r2 = arith.minimumf %a, %b : f16
    %r3 = arith.maximumf %a, %b : f16
    tt.return %r0, %r1, %r2, %r3 : f16, f16, f16, f16
  }
}
