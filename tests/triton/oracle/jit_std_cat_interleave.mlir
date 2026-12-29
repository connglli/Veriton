// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (tl.cat and tl.interleave)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:1,2,3,4 --arg=1=buf:i32:10,20,30,40 --arg=2=buf:i32:8 --arg=3=buf:i32:8 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_cat_interleave(%a_ptr: !tt.ptr<i32>, %b_ptr: !tt.ptr<i32>, %out_cat: !tt.ptr<i32>, %out_ilv: !tt.ptr<i32>) attributes {noinline = false} {
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %a = tt.splat %a_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %a_0 = tt.addptr %a, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %a_1 = tt.load %a_0 : tensor<4x!tt.ptr<i32>>
    %b = tt.splat %b_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %b_2 = tt.addptr %b, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %b_3 = tt.load %b_2 : tensor<4x!tt.ptr<i32>>
    %c = tt.join %a_1, %b_3 : tensor<4xi32> -> tensor<4x2xi32>
    %c_4 = tt.trans %c {order = array<i32: 1, 0>} : tensor<4x2xi32> -> tensor<2x4xi32>
    %c_5 = tt.reshape %c_4 : tensor<2x4xi32> -> tensor<8xi32>
    %ilv = tt.reshape %c : tensor<4x2xi32> -> tensor<8xi32>
    %offs2 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %0 = tt.splat %out_cat : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %1 = tt.addptr %0, %offs2 : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    tt.store %1, %c_5 : tensor<8x!tt.ptr<i32>>
    %2 = tt.splat %out_ilv : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %3 = tt.addptr %2, %offs2 : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    tt.store %3, %ilv : tensor<8x!tt.ptr<i32>>
    tt.return
  }
}
