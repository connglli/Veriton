// Sound: fastmath<nsz> permits either sign of zero on addf and minimumf in both
// veriton-tv and veriton-eval.
// RUN: bash -c 'set -o pipefail; out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "Transformation seems to be correct!"'
// RUN: bash -c 'set -o pipefail; out=$(%veriton-eval --arg=0=0.0 %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "DISAGREE_EQUAL"'
// RUN: bash -c 'set -o pipefail; out=$(%veriton-eval --arg=0=-0.0 %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "DISAGREE_EQUAL"'
module {
  tt.func public @src(%x: f32) -> (f32, f32) {
    %nz = arith.constant -0.0 : f32
    %pz = arith.constant 0.0 : f32
    %a = arith.addf %x, %nz fastmath<nsz> : f32
    %m = arith.minimumf %x, %nz fastmath<nsz> : f32
    %m2 = arith.minimumf %m, %pz fastmath<nsz> : f32
    tt.return %a, %m2 : f32, f32
  }
  tt.func public @tgt(%x: f32) -> (f32, f32) {
    %pz = arith.constant 0.0 : f32
    %a = arith.addf %x, %pz : f32
    %m = arith.minimumf %x, %pz : f32
    tt.return %a, %m : f32, f32
  }
}
