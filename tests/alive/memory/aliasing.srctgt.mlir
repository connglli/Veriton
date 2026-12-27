// Ported from Alive2: alive-tv/memory/aliasing.srctgt.ll
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%flag: i1) -> i16 {
    %c0 = arith.constant dense<0> : tensor<1xi16, #blocked>
    %c1 = arith.constant dense<1> : tensor<1xi16, #blocked>
    %a = ttg.local_alloc %c0 : (tensor<1xi16, #blocked>) -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %b = ttg.local_alloc %c1 : (tensor<1xi16, #blocked>) -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %res = scf.if %flag -> (tensor<1xi16, #blocked>) {
      %vb = ttg.local_load %b : !ttg.memdesc<1xi16, #shared, #smem, mutable> -> tensor<1xi16, #blocked>
      scf.yield %vb : tensor<1xi16, #blocked>
    } else {
      %va = ttg.local_load %a : !ttg.memdesc<1xi16, #shared, #smem, mutable> -> tensor<1xi16, #blocked>
      scf.yield %va : tensor<1xi16, #blocked>
    }
    %out = tt.unsplat %res : tensor<1xi16, #blocked>
    tt.return %out : i16
  }
  tt.func public @tgt(%flag: i1) -> i16 {
    %r = arith.extui %flag : i1 to i16
    tt.return %r : i16
  }
}
