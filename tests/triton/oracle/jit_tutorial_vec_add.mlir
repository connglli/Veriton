// Upstream Triton compiled @triton.jit kernel: python/tutorials/01-vector-add.py (masked 1D vector add)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:1.0,-2.5,3.25,4.0,5.0,6.0,7.0,8.0 --arg=1=buf:f32:0.5,2.5,-1.25,0.0,1.0,2.0,3.0,4.0 --arg=2=buf:f32:8 --arg=3=i32:6 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_vec_add(%x_ptr: !tt.ptr<f32>, %y_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>, %n_elements: i32) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<8xf32>
    %offs = arith.constant 8 : i32
    %pid = tt.get_program_id x : i32
    %offs_0 = arith.muli %pid, %offs : i32
    %offs_1 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %offs_2 = tt.splat %offs_0 : i32 -> tensor<8xi32>
    %offs_3 = arith.addi %offs_2, %offs_1 : tensor<8xi32>
    %mask = tt.splat %n_elements : i32 -> tensor<8xi32>
    %mask_4 = arith.cmpi slt, %offs_3, %mask : tensor<8xi32>
    %x = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %x_5 = tt.addptr %x, %offs_3 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %x_6 = tt.load %x_5, %mask_4, %cst : tensor<8x!tt.ptr<f32>>
    %y = tt.splat %y_ptr : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %y_7 = tt.addptr %y, %offs_3 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %y_8 = tt.load %y_7, %mask_4, %cst : tensor<8x!tt.ptr<f32>>
    %0 = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %1 = tt.addptr %0, %offs_3 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %2 = arith.addf %x_6, %y_8 : tensor<8xf32>
    tt.store %1, %2, %mask_4 : tensor<8x!tt.ptr<f32>>
    tt.return
  }
}
