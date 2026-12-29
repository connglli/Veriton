// Upstream Triton compiled @triton.jit kernel: python/test/unit/language/test_standard.py (signed/unsigned/f32 minimum and maximum)
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i32:-5,-1,0,10 --arg=1=buf:i32:0,50,200,-1 --arg=2=buf:f32:-2.0,0.0,0.5,3.0 --arg=3=buf:i32:4 --arg=4=buf:i32:4 --arg=5=buf:f32:4 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=inline,triton-combine,canonicalize,cse %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @k_minmax_all_int_fp(%si_ptr: !tt.ptr<i32>, %ui_ptr: !tt.ptr<i32>, %fp_ptr: !tt.ptr<f32>, %o_si: !tt.ptr<i32>, %o_ui: !tt.ptr<i32>, %o_fp: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<1.000000e+00> : tensor<4xf32>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<4xf32>
    %cst_1 = arith.constant dense<100> : tensor<4xi32>
    %cst_2 = arith.constant dense<10> : tensor<4xi32>
    %cst_3 = arith.constant dense<2> : tensor<4xi32>
    %cst_4 = arith.constant dense<-1> : tensor<4xi32>
    %offs = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %si = tt.splat %si_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %si_5 = tt.addptr %si, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %si_6 = tt.load %si_5 : tensor<4x!tt.ptr<i32>>
    %ui = tt.splat %ui_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ui_7 = tt.addptr %ui, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %ui_8 = tt.load %ui_7 : tensor<4x!tt.ptr<i32>>
    %fp = tt.splat %fp_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %fp_9 = tt.addptr %fp, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %fp_10 = tt.load %fp_9 : tensor<4x!tt.ptr<f32>>
    %0 = tt.splat %o_si : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %1 = tt.addptr %0, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %2 = arith.maxsi %si_6, %cst_4 : tensor<4xi32>
    %3 = arith.minsi %si_6, %cst_3 : tensor<4xi32>
    %4 = arith.addi %2, %3 : tensor<4xi32>
    tt.store %1, %4 : tensor<4x!tt.ptr<i32>>
    %5 = tt.splat %o_ui : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %6 = tt.addptr %5, %offs : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %7 = arith.maxui %ui_8, %cst_2 : tensor<4xi32>
    %8 = arith.minui %ui_8, %cst_1 : tensor<4xi32>
    %9 = arith.addi %7, %8 : tensor<4xi32>
    tt.store %6, %9 : tensor<4x!tt.ptr<i32>>
    %10 = tt.splat %o_fp : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %11 = tt.addptr %10, %offs : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %12 = arith.maxnumf %fp_10, %cst_0 : tensor<4xf32>
    %13 = arith.minnumf %fp_10, %cst : tensor<4xf32>
    %14 = arith.addf %12, %13 : tensor<4xf32>
    tt.store %11, %14 : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
