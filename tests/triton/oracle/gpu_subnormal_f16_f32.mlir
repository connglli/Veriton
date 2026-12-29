// Upstream Triton executable test: subnormal preservation on GPU vs veriton-eval
// Live GPU vs veriton-eval bit-exact cross-check on f16 and f32 subnormal addition.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f16:0x0001,0x03ff,0x8001,0x0000 --arg=1=buf:f16:0x0001,0x0001,0x0001,0x8000 --arg=2=buf:f32:0x00000001,0x007fffff,0x80000001,0x00000000 --arg=3=buf:f32:0x00000001,0x00000001,0x00000001,0x80000000 --arg=4=buf:f16:4 --arg=5=buf:f32:4 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_subnorm(%A16: !tt.ptr<f16>, %B16: !tt.ptr<f16>, %A32: !tt.ptr<f32>, %B32: !tt.ptr<f32>, %O16: !tt.ptr<f16>, %O32: !tt.ptr<f32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %a16b = tt.splat %A16 : !tt.ptr<f16> -> tensor<4x!tt.ptr<f16>>
    %a16p = tt.addptr %a16b, %off : tensor<4x!tt.ptr<f16>>, tensor<4xi32>
    %a16 = tt.load %a16p : tensor<4x!tt.ptr<f16>>
    %b16b = tt.splat %B16 : !tt.ptr<f16> -> tensor<4x!tt.ptr<f16>>
    %b16p = tt.addptr %b16b, %off : tensor<4x!tt.ptr<f16>>, tensor<4xi32>
    %b16 = tt.load %b16p : tensor<4x!tt.ptr<f16>>
    %r16 = arith.addf %a16, %b16 : tensor<4xf16>
    %a32b = tt.splat %A32 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %a32p = tt.addptr %a32b, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %a32 = tt.load %a32p : tensor<4x!tt.ptr<f32>>
    %b32b = tt.splat %B32 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %b32p = tt.addptr %b32b, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %b32 = tt.load %b32p : tensor<4x!tt.ptr<f32>>
    %r32 = arith.addf %a32, %b32 : tensor<4xf32>
    %o16b = tt.splat %O16 : !tt.ptr<f16> -> tensor<4x!tt.ptr<f16>>
    %o16p = tt.addptr %o16b, %off : tensor<4x!tt.ptr<f16>>, tensor<4xi32>
    tt.store %o16p, %r16 : tensor<4x!tt.ptr<f16>>
    %o32b = tt.splat %O32 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %o32p = tt.addptr %o32b, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %o32p, %r32 : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
