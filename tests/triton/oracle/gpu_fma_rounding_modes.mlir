// Upstream Triton executable test: python/test/unit/language/test_core.py (test_math_fma_rounding_mode)
// Live GPU vs veriton-eval bit-exact cross-check across toward_zero, downward, and upward FMA rounding.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:1.0,1.0,-1.0,-1.0 --arg=1=buf:f32:1.0,1.0,1.0,1.0 --arg=2=buf:f32:0x33800000,0xb3800000,0xb3800000,0x33800000 --arg=3=buf:f32:4 --arg=4=buf:f32:4 --arg=5=buf:f32:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_fma_modes(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>, %W: !tt.ptr<f32>, %Z_rz: !tt.ptr<f32>, %Z_rd: !tt.ptr<f32>, %Z_ru: !tt.ptr<f32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %xb = tt.splat %X : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %xp = tt.addptr %xb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x = tt.load %xp : tensor<4x!tt.ptr<f32>>
    %yb = tt.splat %Y : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %yp = tt.addptr %yb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %y = tt.load %yp : tensor<4x!tt.ptr<f32>>
    %wb = tt.splat %W : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %wp = tt.addptr %wb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %w = tt.load %wp : tensor<4x!tt.ptr<f32>>
    %rz = math.fma %x, %y, %w toward_zero : tensor<4xf32>
    %rd = math.fma %x, %y, %w downward : tensor<4xf32>
    %ru = math.fma %x, %y, %w upward : tensor<4xf32>
    %b0 = tt.splat %Z_rz : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %p0 = tt.addptr %b0, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %p0, %rz : tensor<4x!tt.ptr<f32>>
    %b1 = tt.splat %Z_rd : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %p1 = tt.addptr %b1, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %p1, %rd : tensor<4x!tt.ptr<f32>>
    %b2 = tt.splat %Z_ru : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %p2 = tt.addptr %b2, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %p2, %ru : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
