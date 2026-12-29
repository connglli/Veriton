// Upstream Triton executable test: python/test/unit/language/test_core.py (test_clamp)
// Live GPU vs veriton-eval bit-exact cross-check on tt.clampf (propagateNan = none and all).
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:-5.0,2.0,10.0,0x7fc00000 --arg=1=buf:f32:0.0,0.0,0.0,0.0 --arg=2=buf:f32:4.0,4.0,4.0,4.0 --arg=3=buf:f32:4 --arg=4=buf:f32:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_clamp_both(%X: !tt.ptr<f32>, %LO: !tt.ptr<f32>, %HI: !tt.ptr<f32>, %OUT_NONE: !tt.ptr<f32>, %OUT_ALL: !tt.ptr<f32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %xb = tt.splat %X : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %xp = tt.addptr %xb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x = tt.load %xp : tensor<4x!tt.ptr<f32>>
    %lb = tt.splat %LO : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %lp = tt.addptr %lb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %lo = tt.load %lp : tensor<4x!tt.ptr<f32>>
    %hb = tt.splat %HI : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %hp = tt.addptr %hb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %hi = tt.load %hp : tensor<4x!tt.ptr<f32>>
    %r0 = tt.clampf %x, %lo, %hi, propagateNan = none : tensor<4xf32>
    %r1 = tt.clampf %x, %lo, %hi, propagateNan = all : tensor<4xf32>
    %o0b = tt.splat %OUT_NONE : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %o0p = tt.addptr %o0b, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %o0p, %r0 : tensor<4x!tt.ptr<f32>>
    %o1b = tt.splat %OUT_ALL : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %o1p = tt.addptr %o1b, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %o1p, %r1 : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
