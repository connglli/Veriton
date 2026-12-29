// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_standard.py (test_sort 1D int32 ascending)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:5,-3,9,1,0,-7,4,2 --arg=1=buf:i32:8 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_sort_1d(%in_ptr: !tt.ptr<i32>, %out_ptr: !tt.ptr<i32>) attributes {noinline = false} {
    %ret = arith.constant dense<0> : tensor<1x2x2xi32>
    %ret_0 = arith.constant dense<0> : tensor<2x1x2xi32>
    %ret_1 = arith.constant dense<0> : tensor<2x2x1xi32>
    %ret_2 = arith.constant dense<0> : tensor<1x1x2xi32>
    %ret_3 = arith.constant dense<0> : tensor<1x2x1xi32>
    %ret_4 = arith.constant dense<0> : tensor<2x1x1xi32>
    %offs = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %x = tt.splat %in_ptr : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %x_5 = tt.addptr %x, %offs : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %x_6 = tt.load %x_5 : tensor<8x!tt.ptr<i32>>
    %h = tt.reshape %x_6 : tensor<8xi32> -> tensor<2x2x2xi32>
    %ar = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
    %ar_7 = tt.reshape %ar : tensor<2xi32> -> tensor<1x2x1xi32>
    %iy = "tt.reduce"(%h) <{axis = 2 : i32}> ({
    ^bb0(%iy_73: i32, %iy_74: i32):
      %iy_75 = arith.xori %iy_73, %iy_74 : i32
      tt.reduce.return %iy_75 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %iy_8 = tt.expand_dims %iy {axis = 2 : i32} : tensor<2x2xi32> -> tensor<2x2x1xi32>
    %iy_9 = tt.broadcast %iy_8 : tensor<2x2x1xi32> -> tensor<2x2x2xi32>
    %iy_10 = arith.xori %h, %iy_9 : tensor<2x2x2xi32>
    %ar_11 = tt.reshape %ar : tensor<2xi32> -> tensor<1x1x2xi32>
    %ret_12 = arith.cmpi sgt, %h, %iy_10 : tensor<2x2x2xi32>
    %ret_13 = tt.broadcast %ar_7 : tensor<1x2x1xi32> -> tensor<1x2x2xi32>
    %ret_14 = tt.broadcast %ar_11 : tensor<1x1x2xi32> -> tensor<1x2x2xi32>
    %ret_15 = arith.xori %ret_13, %ret_14 : tensor<1x2x2xi32>
    %ret_16 = arith.cmpi ne, %ret_15, %ret : tensor<1x2x2xi32>
    %ret_17 = tt.broadcast %ret_16 : tensor<1x2x2xi1> -> tensor<2x2x2xi1>
    %ret_18 = arith.cmpi ne, %ret_12, %ret_17 : tensor<2x2x2xi1>
    %ret_19 = arith.select %ret_18, %iy_10, %h : tensor<2x2x2xi1>, tensor<2x2x2xi32>
    %ar_20 = tt.reshape %ar : tensor<2xi32> -> tensor<2x1x1xi32>
    %iy_21 = "tt.reduce"(%ret_19) <{axis = 1 : i32}> ({
    ^bb0(%iy_73: i32, %iy_74: i32):
      %iy_75 = arith.xori %iy_73, %iy_74 : i32
      tt.reduce.return %iy_75 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %iy_22 = tt.expand_dims %iy_21 {axis = 1 : i32} : tensor<2x2xi32> -> tensor<2x1x2xi32>
    %iy_23 = tt.broadcast %iy_22 : tensor<2x1x2xi32> -> tensor<2x2x2xi32>
    %iy_24 = arith.xori %ret_19, %iy_23 : tensor<2x2x2xi32>
    %ret_25 = arith.cmpi sgt, %ret_19, %iy_24 : tensor<2x2x2xi32>
    %ret_26 = tt.broadcast %ar_20 : tensor<2x1x1xi32> -> tensor<2x2x1xi32>
    %ret_27 = tt.broadcast %ar_7 : tensor<1x2x1xi32> -> tensor<2x2x1xi32>
    %ret_28 = arith.xori %ret_26, %ret_27 : tensor<2x2x1xi32>
    %ret_29 = arith.cmpi ne, %ret_28, %ret_1 : tensor<2x2x1xi32>
    %ret_30 = tt.broadcast %ret_29 : tensor<2x2x1xi1> -> tensor<2x2x2xi1>
    %ret_31 = arith.cmpi ne, %ret_25, %ret_30 : tensor<2x2x2xi1>
    %ret_32 = arith.select %ret_31, %iy_24, %ret_19 : tensor<2x2x2xi1>, tensor<2x2x2xi32>
    %iy_33 = "tt.reduce"(%ret_32) <{axis = 2 : i32}> ({
    ^bb0(%iy_73: i32, %iy_74: i32):
      %iy_75 = arith.xori %iy_73, %iy_74 : i32
      tt.reduce.return %iy_75 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %iy_34 = tt.expand_dims %iy_33 {axis = 2 : i32} : tensor<2x2xi32> -> tensor<2x2x1xi32>
    %iy_35 = tt.broadcast %iy_34 : tensor<2x2x1xi32> -> tensor<2x2x2xi32>
    %iy_36 = arith.xori %ret_32, %iy_35 : tensor<2x2x2xi32>
    %ret_37 = arith.cmpi sgt, %ret_32, %iy_36 : tensor<2x2x2xi32>
    %ret_38 = tt.broadcast %ar_20 : tensor<2x1x1xi32> -> tensor<2x1x2xi32>
    %ret_39 = tt.broadcast %ar_11 : tensor<1x1x2xi32> -> tensor<2x1x2xi32>
    %ret_40 = arith.xori %ret_38, %ret_39 : tensor<2x1x2xi32>
    %ret_41 = arith.cmpi ne, %ret_40, %ret_0 : tensor<2x1x2xi32>
    %ret_42 = tt.broadcast %ret_41 : tensor<2x1x2xi1> -> tensor<2x2x2xi1>
    %ret_43 = arith.cmpi ne, %ret_37, %ret_42 : tensor<2x2x2xi1>
    %ret_44 = arith.select %ret_43, %iy_36, %ret_32 : tensor<2x2x2xi1>, tensor<2x2x2xi32>
    %iy_45 = "tt.reduce"(%ret_44) <{axis = 0 : i32}> ({
    ^bb0(%iy_73: i32, %iy_74: i32):
      %iy_75 = arith.xori %iy_73, %iy_74 : i32
      tt.reduce.return %iy_75 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %iy_46 = tt.expand_dims %iy_45 {axis = 0 : i32} : tensor<2x2xi32> -> tensor<1x2x2xi32>
    %iy_47 = tt.broadcast %iy_46 : tensor<1x2x2xi32> -> tensor<2x2x2xi32>
    %iy_48 = arith.xori %ret_44, %iy_47 : tensor<2x2x2xi32>
    %ret_49 = arith.cmpi sgt, %ret_44, %iy_48 : tensor<2x2x2xi32>
    %ret_50 = arith.cmpi ne, %ar_20, %ret_4 : tensor<2x1x1xi32>
    %ret_51 = tt.broadcast %ret_50 : tensor<2x1x1xi1> -> tensor<2x2x2xi1>
    %ret_52 = arith.cmpi ne, %ret_49, %ret_51 : tensor<2x2x2xi1>
    %ret_53 = arith.select %ret_52, %iy_48, %ret_44 : tensor<2x2x2xi1>, tensor<2x2x2xi32>
    %iy_54 = "tt.reduce"(%ret_53) <{axis = 1 : i32}> ({
    ^bb0(%iy_73: i32, %iy_74: i32):
      %iy_75 = arith.xori %iy_73, %iy_74 : i32
      tt.reduce.return %iy_75 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %iy_55 = tt.expand_dims %iy_54 {axis = 1 : i32} : tensor<2x2xi32> -> tensor<2x1x2xi32>
    %iy_56 = tt.broadcast %iy_55 : tensor<2x1x2xi32> -> tensor<2x2x2xi32>
    %iy_57 = arith.xori %ret_53, %iy_56 : tensor<2x2x2xi32>
    %ret_58 = arith.cmpi sgt, %ret_53, %iy_57 : tensor<2x2x2xi32>
    %ret_59 = arith.cmpi ne, %ar_7, %ret_3 : tensor<1x2x1xi32>
    %ret_60 = tt.broadcast %ret_59 : tensor<1x2x1xi1> -> tensor<2x2x2xi1>
    %ret_61 = arith.cmpi ne, %ret_58, %ret_60 : tensor<2x2x2xi1>
    %ret_62 = arith.select %ret_61, %iy_57, %ret_53 : tensor<2x2x2xi1>, tensor<2x2x2xi32>
    %iy_63 = "tt.reduce"(%ret_62) <{axis = 2 : i32}> ({
    ^bb0(%iy_73: i32, %iy_74: i32):
      %iy_75 = arith.xori %iy_73, %iy_74 : i32
      tt.reduce.return %iy_75 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %iy_64 = tt.expand_dims %iy_63 {axis = 2 : i32} : tensor<2x2xi32> -> tensor<2x2x1xi32>
    %iy_65 = tt.broadcast %iy_64 : tensor<2x2x1xi32> -> tensor<2x2x2xi32>
    %iy_66 = arith.xori %ret_62, %iy_65 : tensor<2x2x2xi32>
    %ret_67 = arith.cmpi sgt, %ret_62, %iy_66 : tensor<2x2x2xi32>
    %ret_68 = arith.cmpi ne, %ar_11, %ret_2 : tensor<1x1x2xi32>
    %ret_69 = tt.broadcast %ret_68 : tensor<1x1x2xi1> -> tensor<2x2x2xi1>
    %ret_70 = arith.cmpi ne, %ret_67, %ret_69 : tensor<2x2x2xi1>
    %ret_71 = arith.select %ret_70, %iy_66, %ret_62 : tensor<2x2x2xi1>, tensor<2x2x2xi32>
    %x_72 = tt.reshape %ret_71 : tensor<2x2x2xi32> -> tensor<8xi32>
    %0 = tt.splat %out_ptr : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %1 = tt.addptr %0, %offs : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    tt.store %1, %x_72 : tensor<8x!tt.ptr<i32>>
    tt.return
  }
}
