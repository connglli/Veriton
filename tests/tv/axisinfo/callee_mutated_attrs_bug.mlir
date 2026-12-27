// Unsound interprocedural AxisInfo: ModuleAxisInfoAnalysis mutates @callee arg attrs with bogus divisibility.
// Veriton must snapshot original arg attrs pre-analysis so it catches the violation instead of assuming it.
// CHECK-AXIS-INFO
// ERROR: Unsound AxisInfo claimed
module {
  tt.func private @callee(%x: tensor<4xi32>) -> tensor<4xi32> {
    tt.return %x : tensor<4xi32>
  }
  tt.func public @caller() -> tensor<4xi32> {
    %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %c4 = arith.constant dense<4> : tensor<4xi32>
    %a = tt.call @callee(%r) : (tensor<4xi32>) -> tensor<4xi32>
    %b = tt.call @callee(%c4) : (tensor<4xi32>) -> tensor<4xi32>
    %s = arith.addi %a, %b : tensor<4xi32>
    tt.return %s : tensor<4xi32>
  }
}
