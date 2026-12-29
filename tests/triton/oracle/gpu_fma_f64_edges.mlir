// Upstream Triton executable test: python/test/unit/language/test_core.py (test_math_fma_op_edge_cases, f64)
// Live GPU vs veriton-eval bit-exact cross-check on float64 FMA edge cases.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f64:4 --arg=1=buf:f64:0x7fefffffffffffff,0x8000000000000000,0x0000000000000001,0x8000000000000001 --arg=2=buf:f64:0x4000000000000000,0x3ff0000000000000,0x3fe0000000000000,0x3fe0000000000000 --arg=3=buf:f64:0xffefffffffffffff,0x8000000000000000,0x0000000000000001,0x0000000000000000 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_fma_f64(%Z: !tt.ptr<f64>, %X: !tt.ptr<f64>, %Y: !tt.ptr<f64>, %W: !tt.ptr<f64>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %xb = tt.splat %X : !tt.ptr<f64> -> tensor<4x!tt.ptr<f64>>
    %xp = tt.addptr %xb, %off : tensor<4x!tt.ptr<f64>>, tensor<4xi32>
    %x = tt.load %xp : tensor<4x!tt.ptr<f64>>
    %yb = tt.splat %Y : !tt.ptr<f64> -> tensor<4x!tt.ptr<f64>>
    %yp = tt.addptr %yb, %off : tensor<4x!tt.ptr<f64>>, tensor<4xi32>
    %y = tt.load %yp : tensor<4x!tt.ptr<f64>>
    %wb = tt.splat %W : !tt.ptr<f64> -> tensor<4x!tt.ptr<f64>>
    %wp = tt.addptr %wb, %off : tensor<4x!tt.ptr<f64>>, tensor<4xi32>
    %w = tt.load %wp : tensor<4x!tt.ptr<f64>>
    %z = math.fma %x, %y, %w : tensor<4xf64>
    %zb = tt.splat %Z : !tt.ptr<f64> -> tensor<4x!tt.ptr<f64>>
    %zp = tt.addptr %zb, %off : tensor<4x!tt.ptr<f64>>, tensor<4xi32>
    tt.store %zp, %z : tensor<4x!tt.ptr<f64>>
    tt.return
  }
}
