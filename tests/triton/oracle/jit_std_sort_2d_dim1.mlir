// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_standard.py (test_sort 2D dim=1)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:4,1,3,2,9,5,8,6 --arg=1=buf:i32:8 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_sort_2d(%in_ptr: !tt.ptr<i32>, %out_ptr: !tt.ptr<i32>) attributes {noinline = false} {
    %ret = arith.constant dense<0> : tensor<1x2x2xi32>
    %ret_0 = arith.constant dense<0> : tensor<1x1x2xi32>
    %ret_1 = arith.constant dense<0> : tensor<1x2x1xi32>
    %offs = arith.constant dense<4> : tensor<2x1xi32>
    %rm = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
    %rm_2 = tt.expand_dims %rm {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %rn = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %rn_3 = tt.expand_dims %rn {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %offs_4 = arith.muli %rm_2, %offs : tensor<2x1xi32>
    %offs_5 = tt.broadcast %offs_4 : tensor<2x1xi32> -> tensor<2x4xi32>
    %offs_6 = tt.broadcast %rn_3 : tensor<1x4xi32> -> tensor<2x4xi32>
    %offs_7 = arith.addi %offs_5, %offs_6 : tensor<2x4xi32>
    %x = tt.splat %in_ptr : !tt.ptr<i32> -> tensor<2x4x!tt.ptr<i32>>
    %x_8 = tt.addptr %x, %offs_7 : tensor<2x4x!tt.ptr<i32>>, tensor<2x4xi32>
    %x_9 = tt.load %x_8 : tensor<2x4x!tt.ptr<i32>>
    %h = tt.reshape %x_9 : tensor<2x4xi32> -> tensor<2x2x2xi32>
    %ar = tt.reshape %rm : tensor<2xi32> -> tensor<1x2x1xi32>
    %iy = "tt.reduce"(%h) <{axis = 2 : i32}> ({
    ^bb0(%iy_41: i32, %iy_42: i32):
      %iy_43 = arith.xori %iy_41, %iy_42 : i32
      tt.reduce.return %iy_43 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %iy_10 = tt.expand_dims %iy {axis = 2 : i32} : tensor<2x2xi32> -> tensor<2x2x1xi32>
    %iy_11 = tt.broadcast %iy_10 : tensor<2x2x1xi32> -> tensor<2x2x2xi32>
    %iy_12 = arith.xori %h, %iy_11 : tensor<2x2x2xi32>
    %ar_13 = tt.reshape %rm : tensor<2xi32> -> tensor<1x1x2xi32>
    %ret_14 = arith.cmpi sgt, %h, %iy_12 : tensor<2x2x2xi32>
    %ret_15 = tt.broadcast %ar : tensor<1x2x1xi32> -> tensor<1x2x2xi32>
    %ret_16 = tt.broadcast %ar_13 : tensor<1x1x2xi32> -> tensor<1x2x2xi32>
    %ret_17 = arith.xori %ret_15, %ret_16 : tensor<1x2x2xi32>
    %ret_18 = arith.cmpi ne, %ret_17, %ret : tensor<1x2x2xi32>
    %ret_19 = tt.broadcast %ret_18 : tensor<1x2x2xi1> -> tensor<2x2x2xi1>
    %ret_20 = arith.cmpi ne, %ret_14, %ret_19 : tensor<2x2x2xi1>
    %ret_21 = arith.select %ret_20, %iy_12, %h : tensor<2x2x2xi1>, tensor<2x2x2xi32>
    %iy_22 = "tt.reduce"(%ret_21) <{axis = 1 : i32}> ({
    ^bb0(%iy_41: i32, %iy_42: i32):
      %iy_43 = arith.xori %iy_41, %iy_42 : i32
      tt.reduce.return %iy_43 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %iy_23 = tt.expand_dims %iy_22 {axis = 1 : i32} : tensor<2x2xi32> -> tensor<2x1x2xi32>
    %iy_24 = tt.broadcast %iy_23 : tensor<2x1x2xi32> -> tensor<2x2x2xi32>
    %iy_25 = arith.xori %ret_21, %iy_24 : tensor<2x2x2xi32>
    %ret_26 = arith.cmpi sgt, %ret_21, %iy_25 : tensor<2x2x2xi32>
    %ret_27 = arith.cmpi ne, %ar, %ret_1 : tensor<1x2x1xi32>
    %ret_28 = tt.broadcast %ret_27 : tensor<1x2x1xi1> -> tensor<2x2x2xi1>
    %ret_29 = arith.cmpi ne, %ret_26, %ret_28 : tensor<2x2x2xi1>
    %ret_30 = arith.select %ret_29, %iy_25, %ret_21 : tensor<2x2x2xi1>, tensor<2x2x2xi32>
    %iy_31 = "tt.reduce"(%ret_30) <{axis = 2 : i32}> ({
    ^bb0(%iy_41: i32, %iy_42: i32):
      %iy_43 = arith.xori %iy_41, %iy_42 : i32
      tt.reduce.return %iy_43 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %iy_32 = tt.expand_dims %iy_31 {axis = 2 : i32} : tensor<2x2xi32> -> tensor<2x2x1xi32>
    %iy_33 = tt.broadcast %iy_32 : tensor<2x2x1xi32> -> tensor<2x2x2xi32>
    %iy_34 = arith.xori %ret_30, %iy_33 : tensor<2x2x2xi32>
    %ret_35 = arith.cmpi sgt, %ret_30, %iy_34 : tensor<2x2x2xi32>
    %ret_36 = arith.cmpi ne, %ar_13, %ret_0 : tensor<1x1x2xi32>
    %ret_37 = tt.broadcast %ret_36 : tensor<1x1x2xi1> -> tensor<2x2x2xi1>
    %ret_38 = arith.cmpi ne, %ret_35, %ret_37 : tensor<2x2x2xi1>
    %ret_39 = arith.select %ret_38, %iy_34, %ret_30 : tensor<2x2x2xi1>, tensor<2x2x2xi32>
    %x_40 = tt.reshape %ret_39 : tensor<2x2x2xi32> -> tensor<2x4xi32>
    %0 = tt.splat %out_ptr : !tt.ptr<i32> -> tensor<2x4x!tt.ptr<i32>>
    %1 = tt.addptr %0, %offs_7 : tensor<2x4x!tt.ptr<i32>>, tensor<2x4xi32>
    tt.store %1, %x_40 : tensor<2x4x!tt.ptr<i32>>
    tt.return
  }
}
