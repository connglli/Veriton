// Upstream Triton executable tests: python/test/unit/language/test_core.py
// (test_bfloat16_mul_rounds_to_nearest_even & test_fdiv_ieee_rounding).
// Live GPU vs veriton-eval bit-exact cross-check on bf16 RTNE mul and precise fdiv.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:bf16:0x3f81,0x3f81,0xbf83,0x4005 --arg=1=buf:bf16:0x3f81,0x3f83,0x3f85,0x3f87 --arg=2=buf:bf16:4 --arg=3=buf:f32:1.0,-3.0,1.0,0.0 --arg=4=buf:f32:3.0,2.0,0.0,0.0 --arg=5=buf:f32:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_bf16_mul_and_fdiv(%A: !tt.ptr<bf16>, %B: !tt.ptr<bf16>, %C: !tt.ptr<bf16>, %FX: !tt.ptr<f32>, %FY: !tt.ptr<f32>, %FZ: !tt.ptr<f32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ab = tt.splat %A : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %ap = tt.addptr %ab, %off : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %a = tt.load %ap : tensor<4x!tt.ptr<bf16>>
    %bb = tt.splat %B : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %bp = tt.addptr %bb, %off : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %b = tt.load %bp : tensor<4x!tt.ptr<bf16>>
    %c = arith.mulf %a, %b : tensor<4xbf16>
    %cb = tt.splat %C : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %cp = tt.addptr %cb, %off : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    tt.store %cp, %c : tensor<4x!tt.ptr<bf16>>
    %fxb = tt.splat %FX : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %fxp = tt.addptr %fxb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %fx = tt.load %fxp : tensor<4x!tt.ptr<f32>>
    %fyb = tt.splat %FY : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %fyp = tt.addptr %fyb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %fy = tt.load %fyp : tensor<4x!tt.ptr<f32>>
    %fz = tt.precise_divf %fx, %fy : tensor<4xf32>
    %fzb = tt.splat %FZ : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %fzp = tt.addptr %fzb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %fzp, %fz : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
