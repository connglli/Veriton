// Sound AxisInfo on tt.make_range.
// CHECK-AXIS-INFO
// EXPECT-EVAL: AXISINFO_CONCRETE_OK
module {
  tt.func public @test() -> tensor<4xi32> {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
}
