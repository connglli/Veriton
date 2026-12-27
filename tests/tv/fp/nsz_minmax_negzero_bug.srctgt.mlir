// Verify sound fastmath<nsz> (minimumf of +/-0 with -0 is strictly -0;
// sign-observable nsz consumers return UNKNOWN) and fastmath<contract>
// returns UNKNOWN in both SMT and --concrete-precheck.
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
// RUN: bash -c 'out=$(%veriton-tv --concrete-precheck %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
module {
  tt.func @src() -> f32 {
    %p0 = arith.constant 0.0 : f32
    %m0 = arith.constant -0.0 : f32
    %z = arith.addf %p0, %p0 fastmath<nsz> : f32
    %r = arith.minimumf %z, %m0 : f32
    tt.return %r : f32
  }
  tt.func @tgt() -> f32 {
    %p0 = arith.constant 0.0 : f32
    tt.return %p0 : f32
  }
}
