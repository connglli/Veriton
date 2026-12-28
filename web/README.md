# Veriton Web

Run `veriton-tv`, `veriton-exec`, and `veriton-eval` locally in your browser via WebAssembly. Write or paste Triton MLIR on the left, choose a tool and enter CLI arguments on the right, and inspect the output without any backend server.

## Build

Prerequisites: `python3`, `node`, `bun`, `git`, `cmake`, and `ninja`.

From the repository root:

```sh
./web/build.sh
```

The first build downloads and cross-compiles pinned Emscripten, LLVM/MLIR, Triton MLIR dialects/passes, and Z3 into `web/build/`, runs Node.js probes against `veriton.wasm`, and bundles the static site into `web/dist/`. Subsequent runs reuse cached builds under `web/build/`.

Use `--jobs N` to control build parallelism (default: `4`):

```sh
./web/build.sh --jobs 4
```

Optional environment variables let you reuse existing local checkouts instead of re-cloning:
`VERITON_WEB_EMSDK`, `VERITON_WEB_TRITON_SRC`, `VERITON_WEB_LLVM_SRC`, `VERITON_WEB_Z3_SRC`, and `VERITON_WEB_NATIVE_LLVM_BIN`.

## Test Locally

Serve `web/dist/` with Python's built-in HTTP server:

```sh
python3 -m http.server 8000 --directory web/dist
```

Then open `http://localhost:8000/`.

## Deploy to GitHub Pages

Commit `web/dist/` to the local `web` branch (this does **not** switch branches, touch staged files, or push):

```sh
./web/deploy.sh
```

Then push the `web` branch yourself and configure GitHub Pages (**Settings → Pages → Build and deployment → Deploy from a branch → `web` / `/(root)`**):

```sh
git push origin web
```
