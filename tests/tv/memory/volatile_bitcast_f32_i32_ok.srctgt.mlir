// Verify volatile load of f32 equals volatile load of i32 + bitcast, and
// --smt-dump produces unique SMT-LIB2 declarations (no duplicate vol_read_0).
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: bash -c '%veriton-tv --smt-dump %s | python3 -c "import sys; s=sys.stdin.read(); assert s.count(\"declare-fun vol_read_0_\") <= 2"'
module {
  tt.func @src(%p: !tt.ptr<f32>) -> f32 {
    %v = tt.load %p {isVolatile = true} : !tt.ptr<f32>
    tt.return %v : f32
  }

  tt.func @tgt(%p: !tt.ptr<f32>) -> f32 {
    %pi = tt.bitcast %p : !tt.ptr<f32> -> !tt.ptr<i32>
    %vi = tt.load %pi {isVolatile = true} : !tt.ptr<i32>
    %vf = arith.bitcast %vi : i32 to f32
    tt.return %vf : f32
  }
}
