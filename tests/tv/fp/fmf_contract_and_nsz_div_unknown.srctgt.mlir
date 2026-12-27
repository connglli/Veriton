// Verify sign-observable fastmath<nsz> (divf/copysign/bitcast/store) and
// fastmath<contract> conservatively return UNKNOWN (exit 2) without false
// positives or false negatives in SMT and --concrete-precheck.
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "UNKNOWN:"'
// RUN: bash -c 'out=$(%veriton-tv --concrete-precheck %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "UNKNOWN:"'
module {
  tt.func @src(%a: f32, %b: f32, %c: f32) -> (f32, f32) {
    %m = arith.mulf %a, %b fastmath<contract> : f32
    %f = arith.addf %m, %c fastmath<contract> : f32
    %one = arith.constant 1.0 : f32
    %z = arith.addf %a, %b : f32
    %d = arith.divf %one, %z : f32
    tt.return %f, %d : f32, f32
  }
  tt.func @tgt(%a: f32, %b: f32, %c: f32) -> (f32, f32) {
    %f = math.fma %a, %b, %c : f32
    %one = arith.constant 1.0 : f32
    %z = arith.addf %a, %b fastmath<nsz> : f32
    %d = arith.divf %one, %z : f32
    tt.return %f, %d : f32, f32
  }
}
