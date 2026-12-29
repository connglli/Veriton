// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_annotations.py (tl.assume + multiple_of + max_contiguous + evict_first)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:1.0,2.0,3.0,4.0 --arg=1=buf:f32:4 --arg=2=i32:3 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_hints_evict(%x_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>, %n: i32) attributes {noinline = false} {
    %cst = arith.constant dense<1.000000e+00> : tensor<4xf32>
    %x = arith.constant dense<0.000000e+00> : tensor<4xf32>
    %c0_i32 = arith.constant 0 : i32
    %0 = arith.cmpi sgt, %n, %c0_i32 : i32
    llvm.intr.assume %0 : i1
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32, tt.contiguity = dense<4> : tensor<1xi32>, tt.divisibility = dense<4> : tensor<1xi32>} : tensor<4xi32>
    %x_0 = tt.splat %n : i32 -> tensor<4xi32>
    %x_1 = arith.cmpi slt, %offs, %x_0 : tensor<4xi32>
    %x_2 = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %x_3 = tt.addptr %x_2, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x_4 = tt.load %x_3, %x_1, %x {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_first>} : tensor<4x!tt.ptr<f32>>
    %1 = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %2 = tt.addptr %1, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %3 = arith.addf %x_4, %cst : tensor<4xf32>
    tt.store %2, %3, %x_1 : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
