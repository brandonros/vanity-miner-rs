# vanity-miner-rs

Vanity address, key, and signature search in Rust. Backends: CPU and NVIDIA CUDA.

## Modes

| Cargo feature | Command |
| --- | --- |
| `solana` | `solana-vanity` |
| `bitcoin` | `bitcoin-vanity` |
| `ethereum` | `ethereum-vanity` |
| `shallenge` | `shallenge` |
| `p256-public-key` | `p256-public-key-vanity` |
| `p256-signature` | `p256-signature-vanity` |
| `rsa-pss` | `rsa-pss-signature-vanity` |
| `ml-dsa-public-key` | `ml-dsa-public-key-vanity` |

## Toolchain

`rust-toolchain.toml` pins a nightly with the `nvptx64-nvidia-cuda` target;
rustup installs it on first use. `nix develop` provides the same toolchain,
plus the CUDA headers and libclang that GPU builds need on Linux.

## CPU

```sh
cargo build -p vanity-miner --release --locked --no-default-features --features solana
./target/release/vanity-miner solana-vanity --prefix aaa
```

Combine mode features with commas. Run `<command> --help` for its options.
Address searches accept `--prefix` and `--suffix`; signature searches also need
`--key` and `--message`. Matches print to stdout; Ctrl-C stops the search.

### ML-DSA-65

`ml-dsa-public-key-vanity --prefix <hex>` searches FIPS 204 key-generation
seeds. The first 32 public-key bytes are `rho = SHAKE256(seed || 6 || 5)`, so a
candidate costs one HMAC and one SHAKE256; up to 64 hex digits, prefix only.
`--base58-prefix <text>` instead matches the Bitcoin-alphabet base58 of the raw
key (up to 40 characters). The key encodes to 2665 or 2666 digits, so first
characters past about `Q` are roughly 20x rarer; the startup estimate accounts
for it.
Each match is rebuilt with the RustCrypto `ml-dsa` crate and sign-verified
before printing. The printed seed is the private key; OpenSSL 3.5+ imports it:

```sh
openssl genpkey -algorithm ML-DSA-65 -pkeyopt hexseed:<seed> -out ml-dsa.pem
```

## CUDA · Linux

Kernels and the runner build separately. `crates/kernels` is its own workspace;
its `.cargo/config.toml` targets `nvptx64-nvidia-cuda` with a minimum GPU
architecture of `sm_75`. PTX builds on any OS:

```sh
(cd crates/kernels && cargo build --release)
```

This writes one `<module>.ptx` per kernel crate to
`target/nvptx64-nvidia-cuda/release`; `-p kernel-solana` builds one.

```sh
nix develop --command cargo build -p vanity-miner --release --locked --no-default-features --features gpu,solana
PTX_PATH=target/nvptx64-nvidia-cuda/release ./target/release/vanity-miner solana-vanity --prefix aaa
```

The runner loads `<module>.ptx` from `PTX_PATH` and needs an NVIDIA GPU and
driver. Without Nix, building it needs a CUDA toolkit (`CUDA_PATH` or
`/usr/local/cuda`) and libclang.

## Self-tests

```sh
cargo run -p vanity-miner --release --locked --no-default-features --features self_test -- self-test
```

`self_test` enables all 7 groups; `self_test_solana`, for example, enables one.
Use `self-test --list` to list checks and `self-test --check <name>` to select one.
Add `gpu` to the features and set `PTX_PATH` to run the same checks on CUDA.
