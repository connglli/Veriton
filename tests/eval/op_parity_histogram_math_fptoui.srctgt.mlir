// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-eval --arg=0=#x40400000 %s | grep -q "DISAGREE_EQUAL"
module {
  tt.func public @src(%x: f32) -> (i32, tensor<4xi32>, f32) {
    %u = arith.fptoui %x : f32 to i32
    %p = math.ctpop %u : i32
    %t = math.cttz %u : i32
    %s = arith.addi %p, %t : i32
    %v = arith.constant dense<[0, 1, 1, 2]> : tensor<4xi32>
    %h = tt.histogram %v : tensor<4xi32> -> tensor<4xi32>
    %fl = math.floor %x : f32
    %ce = math.ceil %fl : f32
    %sq = math.sqrt %ce : f32
    %ex = math.exp %sq : f32
    tt.return %s, %h, %ex : i32, tensor<4xi32>, f32
  }
  tt.func public @tgt(%x: f32) -> (i32, tensor<4xi32>, f32) {
    %u = arith.fptoui %x : f32 to i32
    %p = math.ctpop %u : i32
    %t = math.cttz %u : i32
    %s = arith.addi %p, %t : i32
    %v = arith.constant dense<[0, 1, 1, 2]> : tensor<4xi32>
    %h = tt.histogram %v : tensor<4xi32> -> tensor<4xi32>
    %fl = math.floor %x : f32
    %ce = math.ceil %fl : f32
    %sq = math.sqrt %ce : f32
    %ex = math.exp %sq : f32
    tt.return %s, %h, %ex : i32, tensor<4xi32>, f32
  }
}
