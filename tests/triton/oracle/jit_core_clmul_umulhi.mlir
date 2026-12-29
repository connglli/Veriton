// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (tl.clmul and tl.math.umulhi)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:305419896,-1,65537,-2147483647 --arg=1=buf:i32:-1698898192,-1,65537,3 --arg=2=buf:i32:4 --arg=3=buf:i32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_clmul_umulhi(%a_ptr: !tt.ptr<i32>, %b_ptr: !tt.ptr<i32>, %out_clmul: !tt.ptr<i32>, %out_umulhi: !tt.ptr<i32>) attributes {noinline = false} {
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %a = tt.splat %a_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %a_0 = tt.addptr %a, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %a_1 = tt.load %a_0 : tensor<4x!tt.ptr<i32>>
    %b = tt.splat %b_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %b_2 = tt.addptr %b, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %b_3 = tt.load %b_2 : tensor<4x!tt.ptr<i32>>
    %0 = tt.splat %out_clmul : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %1 = tt.addptr %0, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %2 = tt.clmul %a_1, %b_3 : tensor<4xi32>
    tt.store %1, %2 : tensor<4x!tt.ptr<i32>>
    %3 = tt.splat %out_umulhi : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %4 = tt.addptr %3, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %5 = tt.mulhiui %a_1, %b_3 : tensor<4xi32>
    tt.store %4, %5 : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
