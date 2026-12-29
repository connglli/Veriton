// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (expand_dims + 2D outer-product broadcast)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:2,3,5,7 --arg=1=buf:i32:11,13,17,19 --arg=2=buf:i32:16 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_broadcast_expand_2d(%a_ptr: !tt.ptr<i32>, %b_ptr: !tt.ptr<i32>, %out_ptr: !tt.ptr<i32>) attributes {noinline = false} {
    %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %a = tt.splat %a_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %a_0 = tt.addptr %a, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %a_1 = tt.load %a_0 : tensor<4x!tt.ptr<i32>>
    %b = tt.splat %b_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %b_2 = tt.addptr %b, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %b_3 = tt.load %b_2 : tensor<4x!tt.ptr<i32>>
    %m = tt.expand_dims %a_1 {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %m_4 = tt.expand_dims %b_3 {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %m_5 = tt.broadcast %m : tensor<4x1xi32> -> tensor<4x4xi32>
    %m_6 = tt.broadcast %m_4 : tensor<1x4xi32> -> tensor<4x4xi32>
    %m_7 = arith.muli %m_5, %m_6 : tensor<4x4xi32>
    %0 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %1 = tt.splat %out_ptr : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %2 = tt.addptr %1, %0 : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    %3 = tt.reshape %m_7 : tensor<4x4xi32> -> tensor<16xi32>
    tt.store %2, %3 : tensor<16x!tt.ptr<i32>>
    tt.return
  }
}
