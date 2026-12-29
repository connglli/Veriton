// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (double-rounding-free f64/i64 -> bf16)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f64:1.0039063096046448,-1.0039063096046448,3.0,0.0 --arg=1=buf:i64:16777217,9007199254740993,-16777217,0 --arg=2=buf:bf16:4 --arg=3=buf:bf16:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_cast_bf16_f64_i64(%f64_ptr: !tt.ptr<f64>, %i64_ptr: !tt.ptr<i64>, %out_bf1: !tt.ptr<bf16>, %out_bf2: !tt.ptr<bf16>) attributes {noinline = false} {
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %a = tt.splat %f64_ptr : !tt.ptr<f64> -> tensor<4x!tt.ptr<f64>>
    %a_0 = tt.addptr %a, %offs : tensor<4x!tt.ptr<f64>>, tensor<4xi32>
    %a_1 = tt.load %a_0 : tensor<4x!tt.ptr<f64>>
    %b = tt.splat %i64_ptr : !tt.ptr<i64> -> tensor<4x!tt.ptr<i64>>
    %b_2 = tt.addptr %b, %offs : tensor<4x!tt.ptr<i64>>, tensor<4xi32>
    %b_3 = tt.load %b_2 : tensor<4x!tt.ptr<i64>>
    %0 = tt.splat %out_bf1 : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %1 = tt.addptr %0, %offs : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %2 = arith.truncf %a_1 : tensor<4xf64> to tensor<4xbf16>
    tt.store %1, %2 : tensor<4x!tt.ptr<bf16>>
    %3 = tt.splat %out_bf2 : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %4 = tt.addptr %3, %offs : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %5 = arith.sitofp %b_3 : tensor<4xi64> to tensor<4xbf16>
    tt.store %4, %5 : tensor<4x!tt.ptr<bf16>>
    tt.return
  }
}
