// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_core.py (3D sum/max/min along axes 0, 1, 2)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:1,-2,5,3,-4,8,2,7 --arg=1=buf:i32:4 --arg=2=buf:i32:4 --arg=3=buf:i32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_reduce_3d_all_axes(%in_ptr: !tt.ptr<i32>, %o0: !tt.ptr<i32>, %o1: !tt.ptr<i32>, %o2: !tt.ptr<i32>) attributes {noinline = false} {
    %offs = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %x = tt.splat %in_ptr : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %x_0 = tt.addptr %x, %offs : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %x_1 = tt.load %x_0 : tensor<8x!tt.ptr<i32>>
    %x3 = tt.reshape %x_1 : tensor<8xi32> -> tensor<2x2x2xi32>
    %r0 = "tt.reduce"(%x3) <{axis = 0 : i32}> ({
    ^bb0(%r0_4: i32, %r0_5: i32):
      %r0_6 = arith.addi %r0_4, %r0_5 : i32
      tt.reduce.return %r0_6 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %r0_2 = tt.reshape %r0 : tensor<2x2xi32> -> tensor<4xi32>
    %value = "tt.reduce"(%x3) <{axis = 1 : i32}> ({
    ^bb0(%r1_4: i32, %r1_5: i32):
      %value_6 = arith.maxsi %r1_4, %r1_5 : i32
      tt.reduce.return %value_6 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %r1 = tt.reshape %value : tensor<2x2xi32> -> tensor<4xi32>
    %value_3 = "tt.reduce"(%x3) <{axis = 2 : i32}> ({
    ^bb0(%r2_4: i32, %r2_5: i32):
      %value_6 = arith.minsi %r2_4, %r2_5 : i32
      tt.reduce.return %value_6 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %r2 = tt.reshape %value_3 : tensor<2x2xi32> -> tensor<4xi32>
    %o = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %0 = tt.splat %o0 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %1 = tt.addptr %0, %o : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %1, %r0_2 : tensor<4x!tt.ptr<i32>>
    %2 = tt.splat %o1 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %3 = tt.addptr %2, %o : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %3, %r1 : tensor<4x!tt.ptr<i32>>
    %4 = tt.splat %o2 : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %5 = tt.addptr %4, %o : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %5, %r2 : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
