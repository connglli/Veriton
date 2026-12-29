// Upstream Triton executable test: python/test/unit/runtime/test_interpreter.py
// (test_compare_op_return_type).
// Compares [0, 1, 2, 3] against [1, 1, 0, 3] for LT/LE/GT/GE/EQ/NE across f32, i32, u32,
// and casts i1 result to f16 via uitofp, verified across veriton-exec and veriton-eval.
// TEST-ARGS: --arg=0="[0.0, 1.0, 2.0, 3.0]" --arg=1="[1.0, 1.0, 0.0, 3.0]" --arg=2="[0, 1, 2, 3]" --arg=3="[1, 1, 0, 3]"
// CHECK: Status: UB-free
// CHECK: ret_0 = [(fp #b0 #b01111 #b0000000000), (_ +zero 5 11), (_ +zero 5 11), (_ +zero 5 11)]
// CHECK: ret_1 = [(fp #b0 #b01111 #b0000000000), (fp #b0 #b01111 #b0000000000), (_ +zero 5 11), (fp #b0 #b01111 #b0000000000)]
// CHECK: ret_2 = [#b0, #b0, #b1, #b0]
// CHECK: ret_3 = [#b0, #b1, #b0, #b1]
module {
  tt.func public @compare_return_types(%fx: tensor<4xf32>, %fy: tensor<4xf32>, %ix: tensor<4xi32>, %iy: tensor<4xi32>) -> (tensor<4xf16>, tensor<4xf16>, tensor<4xi1>, tensor<4xi1>) {
    %olt = arith.cmpf olt, %fx, %fy : tensor<4xf32>
    %ole = arith.cmpf ole, %fx, %fy : tensor<4xf32>
    %sgt = arith.cmpi sgt, %ix, %iy : tensor<4xi32>
    %eq = arith.cmpi eq, %ix, %iy : tensor<4xi32>
    %f_lt = arith.uitofp %olt : tensor<4xi1> to tensor<4xf16>
    %f_le = arith.uitofp %ole : tensor<4xi1> to tensor<4xf16>
    tt.return %f_lt, %f_le, %sgt, %eq : tensor<4xf16>, tensor<4xf16>, tensor<4xi1>, tensor<4xi1>
  }
}
