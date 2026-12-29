// Verify volatile load of f32 equals volatile load of i32 + bitcast, and
// --smt-dump emits non-empty SMT-LIB2 queries with unique volatile declarations.
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: bash -c 'set -o pipefail; out=$(%veriton-tv --smt-dump %s); rc=$?; test "$rc" -eq 0 && echo "$out" | python3 -c "import re, sys; s = sys.stdin.read(); assert \"Transformation seems to be correct!\" in s; assert \"(assert \" in s and \"vol_read_b4\" in s; blocks = s.split(\"; === SMT query:\")[1:]; assert blocks; assert all(len(re.findall(r\"\\(declare-fun (\\S+)\", b)) == len(set(re.findall(r\"\\(declare-fun (\\S+)\", b))) for b in blocks)"'
module {
  tt.func @src(%p: !tt.ptr<f32>, %k: i32) -> f32 {
    %v = tt.load %p {isVolatile = true} : !tt.ptr<f32>
    tt.return %v : f32
  }

  tt.func @tgt(%p: !tt.ptr<f32>, %k: i32) -> f32 {
    %pi = tt.bitcast %p : !tt.ptr<f32> -> !tt.ptr<i32>
    %vi = tt.load %pi {isVolatile = true} : !tt.ptr<i32>
    %t = arith.addi %vi, %k : i32
    %vi2 = arith.subi %t, %k : i32
    %vf = arith.bitcast %vi2 : i32 to f32
    tt.return %vf : f32
  }
}
