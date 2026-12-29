// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (masked tl.histogram)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:0,2,2,3,1,0,3,2 --arg=1=buf:i8:1,1,0,1,1,1,0,1 --arg=2=buf:i32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_histogram_masked(%in_ptr: !tt.ptr<i32>, %mask_ptr: !tt.ptr<i8>, %out_ptr: !tt.ptr<i32>) attributes {noinline = false} {
    %m = arith.constant dense<0> : tensor<8xi8>
    %offs = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %x = tt.splat %in_ptr : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %x_0 = tt.addptr %x, %offs : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %x_1 = tt.load %x_0 : tensor<8x!tt.ptr<i32>>
    %m_2 = tt.splat %mask_ptr : !tt.ptr<i8> -> tensor<8x!tt.ptr<i8>>
    %m_3 = tt.addptr %m_2, %offs : tensor<8x!tt.ptr<i8>>, tensor<8xi32>
    %m_4 = tt.load %m_3 : tensor<8x!tt.ptr<i8>>
    %m_5 = arith.cmpi ne, %m_4, %m : tensor<8xi8>
    %h = tt.histogram %x_1, %m_5 : tensor<8xi32> -> tensor<4xi32>
    %0 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %1 = tt.splat %out_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %2 = tt.addptr %1, %0 : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %2, %h : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
