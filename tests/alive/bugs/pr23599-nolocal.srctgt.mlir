// Ported from Alive2: alive-tv/bugs/pr23599-nolocal.srctgt.ll
// ERROR: Mismatch in global memory
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%ether_src: !tt.ptr<i16>, %ether_dst: !tt.ptr<i16>, %glb: !tt.ptr<i16>) {
    %c0 = arith.constant 0 : i16
    %z = tt.splat %c0 : i16 -> tensor<1xi16, #blocked>
    %o0 = arith.constant 0 : i64
    %e0 = ttg.local_alloc : () -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %o1 = arith.constant 1 : i64
    %e1 = ttg.local_alloc : () -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %o2 = arith.constant 2 : i64
    %e2 = ttg.local_alloc : () -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %o3 = arith.constant 3 : i64
    %e3 = ttg.local_alloc : () -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %o4 = arith.constant 4 : i64
    %e4 = ttg.local_alloc : () -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %o5 = arith.constant 5 : i64
    %e5 = ttg.local_alloc : () -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    ttg.local_store %z, %e0 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    ttg.local_store %z, %e1 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    ttg.local_store %z, %e2 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    ttg.local_store %z, %e3 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    ttg.local_store %z, %e4 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    ttg.local_store %z, %e5 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %ps0 = tt.addptr %ether_src, %o0 : !tt.ptr<i16>, i64
    %vs0 = tt.load %ps0 : !tt.ptr<i16>
    %vst0 = tt.splat %vs0 : i16 -> tensor<1xi16, #blocked>
    ttg.local_store %vst0, %e3 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %ps1 = tt.addptr %ether_src, %o1 : !tt.ptr<i16>, i64
    %vs1 = tt.load %ps1 : !tt.ptr<i16>
    %vst1 = tt.splat %vs1 : i16 -> tensor<1xi16, #blocked>
    ttg.local_store %vst1, %e4 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %ps2 = tt.addptr %ether_src, %o2 : !tt.ptr<i16>, i64
    %vs2 = tt.load %ps2 : !tt.ptr<i16>
    %vst2 = tt.splat %vs2 : i16 -> tensor<1xi16, #blocked>
    ttg.local_store %vst2, %e5 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %pd0 = tt.addptr %ether_dst, %o0 : !tt.ptr<i16>, i64
    %vd0 = tt.load %pd0 : !tt.ptr<i16>
    %vdt0 = tt.splat %vd0 : i16 -> tensor<1xi16, #blocked>
    ttg.local_store %vdt0, %e0 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %pd1 = tt.addptr %ether_dst, %o1 : !tt.ptr<i16>, i64
    %vd1 = tt.load %pd1 : !tt.ptr<i16>
    %vdt1 = tt.splat %vd1 : i16 -> tensor<1xi16, #blocked>
    ttg.local_store %vdt1, %e1 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %pd2 = tt.addptr %ether_dst, %o2 : !tt.ptr<i16>, i64
    %vd2 = tt.load %pd2 : !tt.ptr<i16>
    %vdt2 = tt.splat %vd2 : i16 -> tensor<1xi16, #blocked>
    ttg.local_store %vdt2, %e2 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %gt0 = ttg.local_load %e0 : !ttg.memdesc<1xi16, #shared, #smem, mutable> -> tensor<1xi16, #blocked>
    %gv0 = tt.unsplat %gt0 : tensor<1xi16, #blocked>
    %pg0 = tt.addptr %glb, %o0 : !tt.ptr<i16>, i64
    tt.store %pg0, %gv0 : !tt.ptr<i16>
    %gt1 = ttg.local_load %e1 : !ttg.memdesc<1xi16, #shared, #smem, mutable> -> tensor<1xi16, #blocked>
    %gv1 = tt.unsplat %gt1 : tensor<1xi16, #blocked>
    %pg1 = tt.addptr %glb, %o1 : !tt.ptr<i16>, i64
    tt.store %pg1, %gv1 : !tt.ptr<i16>
    %gt2 = ttg.local_load %e2 : !ttg.memdesc<1xi16, #shared, #smem, mutable> -> tensor<1xi16, #blocked>
    %gv2 = tt.unsplat %gt2 : tensor<1xi16, #blocked>
    %pg2 = tt.addptr %glb, %o2 : !tt.ptr<i16>, i64
    tt.store %pg2, %gv2 : !tt.ptr<i16>
    %gt3 = ttg.local_load %e3 : !ttg.memdesc<1xi16, #shared, #smem, mutable> -> tensor<1xi16, #blocked>
    %gv3 = tt.unsplat %gt3 : tensor<1xi16, #blocked>
    %pg3 = tt.addptr %glb, %o3 : !tt.ptr<i16>, i64
    tt.store %pg3, %gv3 : !tt.ptr<i16>
    %gt4 = ttg.local_load %e4 : !ttg.memdesc<1xi16, #shared, #smem, mutable> -> tensor<1xi16, #blocked>
    %gv4 = tt.unsplat %gt4 : tensor<1xi16, #blocked>
    %pg4 = tt.addptr %glb, %o4 : !tt.ptr<i16>, i64
    tt.store %pg4, %gv4 : !tt.ptr<i16>
    %gt5 = ttg.local_load %e5 : !ttg.memdesc<1xi16, #shared, #smem, mutable> -> tensor<1xi16, #blocked>
    %gv5 = tt.unsplat %gt5 : tensor<1xi16, #blocked>
    %pg5 = tt.addptr %glb, %o5 : !tt.ptr<i16>, i64
    tt.store %pg5, %gv5 : !tt.ptr<i16>
    tt.return
  }
  tt.func public @tgt(%ether_src: !tt.ptr<i16>, %ether_dst: !tt.ptr<i16>, %glb: !tt.ptr<i16>) {
    %c0 = arith.constant 0 : i16
    %z = tt.splat %c0 : i16 -> tensor<1xi16, #blocked>
    %o0 = arith.constant 0 : i64
    %e0 = ttg.local_alloc : () -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %o1 = arith.constant 1 : i64
    %e1 = ttg.local_alloc : () -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %o2 = arith.constant 2 : i64
    %e2 = ttg.local_alloc : () -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %o3 = arith.constant 3 : i64
    %e3 = ttg.local_alloc : () -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %o4 = arith.constant 4 : i64
    %e4 = ttg.local_alloc : () -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %o5 = arith.constant 5 : i64
    %e5 = ttg.local_alloc : () -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %ps0 = tt.addptr %ether_src, %o0 : !tt.ptr<i16>, i64
    %vs0 = tt.load %ps0 : !tt.ptr<i16>
    %vst0 = tt.splat %vs0 : i16 -> tensor<1xi16, #blocked>
    ttg.local_store %vst0, %e3 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %ps1 = tt.addptr %ether_src, %o1 : !tt.ptr<i16>, i64
    %vs1 = tt.load %ps1 : !tt.ptr<i16>
    %vst1 = tt.splat %vs1 : i16 -> tensor<1xi16, #blocked>
    ttg.local_store %vst1, %e4 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %ps2 = tt.addptr %ether_src, %o2 : !tt.ptr<i16>, i64
    %vs2 = tt.load %ps2 : !tt.ptr<i16>
    %vst2 = tt.splat %vs2 : i16 -> tensor<1xi16, #blocked>
    ttg.local_store %vst2, %e5 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %pd0 = tt.addptr %ether_dst, %o0 : !tt.ptr<i16>, i64
    %vd0 = tt.load %pd0 : !tt.ptr<i16>
    %vdt0 = tt.splat %vd0 : i16 -> tensor<1xi16, #blocked>
    ttg.local_store %vdt0, %e0 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %pd1 = tt.addptr %ether_dst, %o1 : !tt.ptr<i16>, i64
    %vd1 = tt.load %pd1 : !tt.ptr<i16>
    %vdt1 = tt.splat %vd1 : i16 -> tensor<1xi16, #blocked>
    ttg.local_store %vdt1, %e1 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %pd2 = tt.addptr %ether_dst, %o2 : !tt.ptr<i16>, i64
    %vd2 = tt.load %pd2 : !tt.ptr<i16>
    %vdt2 = tt.splat %vd2 : i16 -> tensor<1xi16, #blocked>
    ttg.local_store %vdt2, %e2 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    ttg.local_store %z, %e3 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    ttg.local_store %z, %e4 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    ttg.local_store %z, %e5 : tensor<1xi16, #blocked> -> !ttg.memdesc<1xi16, #shared, #smem, mutable>
    %gt0 = ttg.local_load %e0 : !ttg.memdesc<1xi16, #shared, #smem, mutable> -> tensor<1xi16, #blocked>
    %gv0 = tt.unsplat %gt0 : tensor<1xi16, #blocked>
    %pg0 = tt.addptr %glb, %o0 : !tt.ptr<i16>, i64
    tt.store %pg0, %gv0 : !tt.ptr<i16>
    %gt1 = ttg.local_load %e1 : !ttg.memdesc<1xi16, #shared, #smem, mutable> -> tensor<1xi16, #blocked>
    %gv1 = tt.unsplat %gt1 : tensor<1xi16, #blocked>
    %pg1 = tt.addptr %glb, %o1 : !tt.ptr<i16>, i64
    tt.store %pg1, %gv1 : !tt.ptr<i16>
    %gt2 = ttg.local_load %e2 : !ttg.memdesc<1xi16, #shared, #smem, mutable> -> tensor<1xi16, #blocked>
    %gv2 = tt.unsplat %gt2 : tensor<1xi16, #blocked>
    %pg2 = tt.addptr %glb, %o2 : !tt.ptr<i16>, i64
    tt.store %pg2, %gv2 : !tt.ptr<i16>
    %gt3 = ttg.local_load %e3 : !ttg.memdesc<1xi16, #shared, #smem, mutable> -> tensor<1xi16, #blocked>
    %gv3 = tt.unsplat %gt3 : tensor<1xi16, #blocked>
    %pg3 = tt.addptr %glb, %o3 : !tt.ptr<i16>, i64
    tt.store %pg3, %gv3 : !tt.ptr<i16>
    %gt4 = ttg.local_load %e4 : !ttg.memdesc<1xi16, #shared, #smem, mutable> -> tensor<1xi16, #blocked>
    %gv4 = tt.unsplat %gt4 : tensor<1xi16, #blocked>
    %pg4 = tt.addptr %glb, %o4 : !tt.ptr<i16>, i64
    tt.store %pg4, %gv4 : !tt.ptr<i16>
    %gt5 = ttg.local_load %e5 : !ttg.memdesc<1xi16, #shared, #smem, mutable> -> tensor<1xi16, #blocked>
    %gv5 = tt.unsplat %gt5 : tensor<1xi16, #blocked>
    %pg5 = tt.addptr %glb, %o5 : !tt.ptr<i16>, i64
    tt.store %pg5, %gv5 : !tt.ptr<i16>
    tt.return
  }
}
