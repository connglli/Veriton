// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_standard.py (test_sort 1D f32 descending with -0.0)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:f32:1.5,-2.0,0.0,3.0,0x80000000,1.5,4.0,-1.0 --arg=1=buf:f32:8 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_sort_1d(%in_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>) attributes {noinline = false} {
    %ret = arith.constant dense<0> : tensor<1x2x2xi32>
    %ret_0 = arith.constant dense<0> : tensor<2x1x2xi32>
    %ret_1 = arith.constant dense<0> : tensor<2x2x1xi32>
    %ret_2 = arith.constant dense<1> : tensor<1x1x2xi32>
    %ret_3 = arith.constant dense<1> : tensor<1x2x1xi32>
    %ret_4 = arith.constant dense<1> : tensor<2x1x1xi32>
    %ret_5 = arith.constant dense<0> : tensor<1x1x2xi32>
    %ret_6 = arith.constant dense<0> : tensor<1x2x1xi32>
    %ret_7 = arith.constant dense<0> : tensor<2x1x1xi32>
    %offs = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %x = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %x_8 = tt.addptr %x, %offs : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %x_9 = tt.load %x_8 : tensor<8x!tt.ptr<f32>>
    %h = tt.reshape %x_9 : tensor<8xf32> -> tensor<2x2x2xf32>
    %ar = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
    %ar_10 = tt.reshape %ar : tensor<2xi32> -> tensor<1x2x1xi32>
    %ix = tt.bitcast %h : tensor<2x2x2xf32> -> tensor<2x2x2xi32>
    %iy = "tt.reduce"(%ix) <{axis = 2 : i32}> ({
    ^bb0(%iy_89: i32, %iy_90: i32):
      %iy_91 = arith.xori %iy_89, %iy_90 : i32
      tt.reduce.return %iy_91 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %iy_11 = tt.expand_dims %iy {axis = 2 : i32} : tensor<2x2xi32> -> tensor<2x2x1xi32>
    %iy_12 = tt.broadcast %iy_11 : tensor<2x2x1xi32> -> tensor<2x2x2xi32>
    %iy_13 = arith.xori %ix, %iy_12 : tensor<2x2x2xi32>
    %y = tt.bitcast %iy_13 : tensor<2x2x2xi32> -> tensor<2x2x2xf32>
    %ar_14 = tt.reshape %ar : tensor<2xi32> -> tensor<1x1x2xi32>
    %ret_15 = arith.cmpf ogt, %h, %y : tensor<2x2x2xf32>
    %ret_16 = tt.broadcast %ar_10 : tensor<1x2x1xi32> -> tensor<1x2x2xi32>
    %ret_17 = tt.broadcast %ar_14 : tensor<1x1x2xi32> -> tensor<1x2x2xi32>
    %ret_18 = arith.xori %ret_16, %ret_17 : tensor<1x2x2xi32>
    %ret_19 = arith.cmpi ne, %ret_18, %ret : tensor<1x2x2xi32>
    %ret_20 = tt.broadcast %ret_19 : tensor<1x2x2xi1> -> tensor<2x2x2xi1>
    %ret_21 = arith.cmpi ne, %ret_15, %ret_20 : tensor<2x2x2xi1>
    %ret_22 = arith.select %ret_21, %y, %h : tensor<2x2x2xi1>, tensor<2x2x2xf32>
    %ar_23 = tt.reshape %ar : tensor<2xi32> -> tensor<2x1x1xi32>
    %ix_24 = tt.bitcast %ret_22 : tensor<2x2x2xf32> -> tensor<2x2x2xi32>
    %iy_25 = "tt.reduce"(%ix_24) <{axis = 1 : i32}> ({
    ^bb0(%iy_89: i32, %iy_90: i32):
      %iy_91 = arith.xori %iy_89, %iy_90 : i32
      tt.reduce.return %iy_91 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %iy_26 = tt.expand_dims %iy_25 {axis = 1 : i32} : tensor<2x2xi32> -> tensor<2x1x2xi32>
    %iy_27 = tt.broadcast %iy_26 : tensor<2x1x2xi32> -> tensor<2x2x2xi32>
    %iy_28 = arith.xori %ix_24, %iy_27 : tensor<2x2x2xi32>
    %y_29 = tt.bitcast %iy_28 : tensor<2x2x2xi32> -> tensor<2x2x2xf32>
    %ret_30 = arith.cmpf ogt, %ret_22, %y_29 : tensor<2x2x2xf32>
    %ret_31 = tt.broadcast %ar_23 : tensor<2x1x1xi32> -> tensor<2x2x1xi32>
    %ret_32 = tt.broadcast %ar_10 : tensor<1x2x1xi32> -> tensor<2x2x1xi32>
    %ret_33 = arith.xori %ret_31, %ret_32 : tensor<2x2x1xi32>
    %ret_34 = arith.cmpi ne, %ret_33, %ret_1 : tensor<2x2x1xi32>
    %ret_35 = tt.broadcast %ret_34 : tensor<2x2x1xi1> -> tensor<2x2x2xi1>
    %ret_36 = arith.cmpi ne, %ret_30, %ret_35 : tensor<2x2x2xi1>
    %ret_37 = arith.select %ret_36, %y_29, %ret_22 : tensor<2x2x2xi1>, tensor<2x2x2xf32>
    %ix_38 = tt.bitcast %ret_37 : tensor<2x2x2xf32> -> tensor<2x2x2xi32>
    %iy_39 = "tt.reduce"(%ix_38) <{axis = 2 : i32}> ({
    ^bb0(%iy_89: i32, %iy_90: i32):
      %iy_91 = arith.xori %iy_89, %iy_90 : i32
      tt.reduce.return %iy_91 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %iy_40 = tt.expand_dims %iy_39 {axis = 2 : i32} : tensor<2x2xi32> -> tensor<2x2x1xi32>
    %iy_41 = tt.broadcast %iy_40 : tensor<2x2x1xi32> -> tensor<2x2x2xi32>
    %iy_42 = arith.xori %ix_38, %iy_41 : tensor<2x2x2xi32>
    %y_43 = tt.bitcast %iy_42 : tensor<2x2x2xi32> -> tensor<2x2x2xf32>
    %ret_44 = arith.cmpf ogt, %ret_37, %y_43 : tensor<2x2x2xf32>
    %ret_45 = tt.broadcast %ar_23 : tensor<2x1x1xi32> -> tensor<2x1x2xi32>
    %ret_46 = tt.broadcast %ar_14 : tensor<1x1x2xi32> -> tensor<2x1x2xi32>
    %ret_47 = arith.xori %ret_45, %ret_46 : tensor<2x1x2xi32>
    %ret_48 = arith.cmpi ne, %ret_47, %ret_0 : tensor<2x1x2xi32>
    %ret_49 = tt.broadcast %ret_48 : tensor<2x1x2xi1> -> tensor<2x2x2xi1>
    %ret_50 = arith.cmpi ne, %ret_44, %ret_49 : tensor<2x2x2xi1>
    %ret_51 = arith.select %ret_50, %y_43, %ret_37 : tensor<2x2x2xi1>, tensor<2x2x2xf32>
    %ix_52 = tt.bitcast %ret_51 : tensor<2x2x2xf32> -> tensor<2x2x2xi32>
    %iy_53 = "tt.reduce"(%ix_52) <{axis = 0 : i32}> ({
    ^bb0(%iy_89: i32, %iy_90: i32):
      %iy_91 = arith.xori %iy_89, %iy_90 : i32
      tt.reduce.return %iy_91 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %iy_54 = tt.expand_dims %iy_53 {axis = 0 : i32} : tensor<2x2xi32> -> tensor<1x2x2xi32>
    %iy_55 = tt.broadcast %iy_54 : tensor<1x2x2xi32> -> tensor<2x2x2xi32>
    %iy_56 = arith.xori %ix_52, %iy_55 : tensor<2x2x2xi32>
    %y_57 = tt.bitcast %iy_56 : tensor<2x2x2xi32> -> tensor<2x2x2xf32>
    %ret_58 = arith.cmpf ogt, %ret_51, %y_57 : tensor<2x2x2xf32>
    %ret_59 = arith.xori %ar_23, %ret_4 : tensor<2x1x1xi32>
    %ret_60 = arith.cmpi ne, %ret_59, %ret_7 : tensor<2x1x1xi32>
    %ret_61 = tt.broadcast %ret_60 : tensor<2x1x1xi1> -> tensor<2x2x2xi1>
    %ret_62 = arith.cmpi ne, %ret_58, %ret_61 : tensor<2x2x2xi1>
    %ret_63 = arith.select %ret_62, %y_57, %ret_51 : tensor<2x2x2xi1>, tensor<2x2x2xf32>
    %ix_64 = tt.bitcast %ret_63 : tensor<2x2x2xf32> -> tensor<2x2x2xi32>
    %iy_65 = "tt.reduce"(%ix_64) <{axis = 1 : i32}> ({
    ^bb0(%iy_89: i32, %iy_90: i32):
      %iy_91 = arith.xori %iy_89, %iy_90 : i32
      tt.reduce.return %iy_91 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %iy_66 = tt.expand_dims %iy_65 {axis = 1 : i32} : tensor<2x2xi32> -> tensor<2x1x2xi32>
    %iy_67 = tt.broadcast %iy_66 : tensor<2x1x2xi32> -> tensor<2x2x2xi32>
    %iy_68 = arith.xori %ix_64, %iy_67 : tensor<2x2x2xi32>
    %y_69 = tt.bitcast %iy_68 : tensor<2x2x2xi32> -> tensor<2x2x2xf32>
    %ret_70 = arith.cmpf ogt, %ret_63, %y_69 : tensor<2x2x2xf32>
    %ret_71 = arith.xori %ar_10, %ret_3 : tensor<1x2x1xi32>
    %ret_72 = arith.cmpi ne, %ret_71, %ret_6 : tensor<1x2x1xi32>
    %ret_73 = tt.broadcast %ret_72 : tensor<1x2x1xi1> -> tensor<2x2x2xi1>
    %ret_74 = arith.cmpi ne, %ret_70, %ret_73 : tensor<2x2x2xi1>
    %ret_75 = arith.select %ret_74, %y_69, %ret_63 : tensor<2x2x2xi1>, tensor<2x2x2xf32>
    %ix_76 = tt.bitcast %ret_75 : tensor<2x2x2xf32> -> tensor<2x2x2xi32>
    %iy_77 = "tt.reduce"(%ix_76) <{axis = 2 : i32}> ({
    ^bb0(%iy_89: i32, %iy_90: i32):
      %iy_91 = arith.xori %iy_89, %iy_90 : i32
      tt.reduce.return %iy_91 : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %iy_78 = tt.expand_dims %iy_77 {axis = 2 : i32} : tensor<2x2xi32> -> tensor<2x2x1xi32>
    %iy_79 = tt.broadcast %iy_78 : tensor<2x2x1xi32> -> tensor<2x2x2xi32>
    %iy_80 = arith.xori %ix_76, %iy_79 : tensor<2x2x2xi32>
    %y_81 = tt.bitcast %iy_80 : tensor<2x2x2xi32> -> tensor<2x2x2xf32>
    %ret_82 = arith.cmpf ogt, %ret_75, %y_81 : tensor<2x2x2xf32>
    %ret_83 = arith.xori %ar_14, %ret_2 : tensor<1x1x2xi32>
    %ret_84 = arith.cmpi ne, %ret_83, %ret_5 : tensor<1x1x2xi32>
    %ret_85 = tt.broadcast %ret_84 : tensor<1x1x2xi1> -> tensor<2x2x2xi1>
    %ret_86 = arith.cmpi ne, %ret_82, %ret_85 : tensor<2x2x2xi1>
    %ret_87 = arith.select %ret_86, %y_81, %ret_75 : tensor<2x2x2xi1>, tensor<2x2x2xf32>
    %x_88 = tt.reshape %ret_87 : tensor<2x2x2xf32> -> tensor<8xf32>
    %0 = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %1 = tt.addptr %0, %offs : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    tt.store %1, %x_88 : tensor<8x!tt.ptr<f32>>
    tt.return
  }
}
