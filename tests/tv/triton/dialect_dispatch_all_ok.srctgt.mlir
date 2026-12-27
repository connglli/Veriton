// Sound: exercises every SMT dialect module (arith, ub, math, tt, llvm, ttg, builtin, scf) in one test.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%x: i32, %c: i1) -> tensor<4xi32, #blocked> {
    %c0 = arith.constant 0 : i32
    %pos = arith.cmpi sge, %x, %c0 : i32
    llvm.intr.assume %pos : i1
    %a = math.absi %x : i32
    %p = ub.poison : i32
    %chosen = scf.if %c -> (i32) {
      scf.yield %a : i32
    } else {
      scf.yield %p : i32
    }
    %s = tt.splat %chosen : i32 -> tensor<4xi32, #blocked>
    %u = builtin.unrealized_conversion_cast %s : tensor<4xi32, #blocked> to tensor<4xi32, #blocked>
    %cl = ttg.convert_layout %u : tensor<4xi32, #blocked> -> tensor<4xi32, #blocked>
    tt.return %cl : tensor<4xi32, #blocked>
  }
  tt.func public @tgt(%x: i32, %c: i1) -> tensor<4xi32, #blocked> {
    %c0 = arith.constant 0 : i32
    %pos = arith.cmpi sge, %x, %c0 : i32
    llvm.intr.assume %pos : i1
    %s = tt.splat %x : i32 -> tensor<4xi32, #blocked>
    tt.return %s : tensor<4xi32, #blocked>
  }
}
