// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_standard.py (test_flip 3D dim=2)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:0,1,2,3,4,5,6,7 --arg=1=buf:i32:8 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_flip_3d(%in_ptr: !tt.ptr<i32>, %out_ptr: !tt.ptr<i32>) attributes {noinline = false} {
    %offs = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %x = tt.splat %in_ptr : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %x_0 = tt.addptr %x, %offs : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %x_1 = tt.load %x_0 : tensor<8x!tt.ptr<i32>>
    %x_2 = tt.reshape %x_1 : tensor<8xi32> -> tensor<2x2x2xi32>
    %y = "tt.reduce"(%x_2) <{axis = 2 : i32}> ({
    ^bb0(%y_6: i32, %y_7: i32):
      %y_8 = arith.xori %y_6, %y_7 : i32
      tt.reduce.return %y_8 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %y_3 = tt.expand_dims %y {axis = 2 : i32} : tensor<2x2xi32> -> tensor<2x2x1xi32>
    %y_4 = tt.broadcast %y_3 : tensor<2x2x1xi32> -> tensor<2x2x2xi32>
    %y_5 = arith.xori %x_2, %y_4 : tensor<2x2x2xi32>
    %0 = tt.splat %out_ptr : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %1 = tt.addptr %0, %offs : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %2 = tt.reshape %y_5 : tensor<2x2x2xi32> -> tensor<8xi32>
    tt.store %1, %2 : tensor<8x!tt.ptr<i32>>
    tt.return
  }
}
