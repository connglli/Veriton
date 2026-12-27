// Sound AxisInfo: multiplying range by 4 yields divisibility 4.
// CHECK-AXIS-INFO
// EXPECT-EVAL: AXISINFO_CONCRETE_OK
module {
  tt.func public @test() -> tensor<4xi32> {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %c4 = arith.constant dense<4> : tensor<4xi32>
    %m = arith.muli %r, %c4 : tensor<4xi32>
    tt.return %m : tensor<4xi32>
  }
}
