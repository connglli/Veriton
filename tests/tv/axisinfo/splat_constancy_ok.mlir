// Sound AxisInfo: splat of scalar arg has full constancy.
// CHECK-AXIS-INFO
// EXPECT-EVAL: AXISINFO_CONCRETE_OK
module {
  tt.func public @test(%x: i32 {tt.divisibility = 8 : i32}) -> tensor<4xi32> {
    %s = tt.splat %x : i32 -> tensor<4xi32>
    tt.return %s : tensor<4xi32>
  }
}
