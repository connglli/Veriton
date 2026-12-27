// Ported from Alive2: alive-tv/memory/load-ptr-vec.ident.ll
module {
  tt.func public @fn(%in: !tt.ptr<i64>) -> tensor<4xi32> {
    %rng = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %sp = tt.splat %in : !tt.ptr<i64> -> tensor<4x!tt.ptr<i64>>
    %ptrs = tt.addptr %sp, %rng : tensor<4x!tt.ptr<i64>>, tensor<4xi32>
    %t17 = tt.load %ptrs : tensor<4x!tt.ptr<i64>>
    %z = arith.constant dense<0> : tensor<4xi64>
    %t18 = arith.cmpi eq, %t17, %z : tensor<4xi64>
    %t19 = arith.extui %t18 : tensor<4xi1> to tensor<4xi32>
    tt.return %t19 : tensor<4xi32>
  }
}
