# Partial residency mechanics: OS and engine control of which weight pages are in RAM (as of November 2026)

Conventions: "UNVERIFIED" marks claims from background knowledge or secondary sources that were not confirmed against a primary source in this session. Dates are given where a claim is older than 2026.

## 1. mmap semantics that matter for weights (file-backed vs anonymous, sharing, memory pressure per OS)

### Takeaway
A read-only file-backed mapping gives clean pages that the kernel can drop and re-read at any time without swap, that are shared across processes, and that (on Apple platforms) do not count toward the footprint ledger; the price is that residency is the kernel's decision, and under pressure the engine re-faults from flash instead of being killed. Anonymous copies of weights are the opposite: they count fully, need zram/compressor/swap to evict, and on phones are what gets a process killed.

### Cited Findings
- llama.cpp maps the model file `PROT_READ` with `MAP_SHARED` only; `MAP_PRIVATE` is never used: `addr = mmap(NULL, file->size(), PROT_READ, flags, fd, 0)` with `int flags = MAP_SHARED;` — [llama.cpp src/llama-mmap.cpp (master, Nov 2026)](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-mmap.cpp)
- After `MADV_DONTNEED`, shared file / shmem pages are repopulated from the underlying file on next access; anonymous private pages become zero-fill-on-demand. For shared mappings freeing may be delayed but RSS drops immediately — [madvise(2)](https://man7.org/linux/man-pages/man2/madvise.2.html)
- Apple `footprint(1)`: footprint equals total Dirty memory, defined as "Memory that has been written to and is neither backed by a file nor marked reclaimable"; Clean is resident memory that is neither reclaimable nor dirty; "file-backed memory, even if dirty, can be automatically evicted from memory and re-read from disk on demand"; too much clean memory can still cause thrashing — [footprint(1) man page](https://keith.github.io/xcode-man-pages/footprint.1.html)
- `footprint(1)`: `phys_footprint` is a per-process kernel ledger that "triggers actions when a process exceeds a memory limit" — [footprint(1) man page](https://keith.github.io/xcode-man-pages/footprint.1.html)
- xnu definition quoted on Apple forums: phys_footprint = (internal − alternate_accounting) + (internal_compressed − alternate_accounting_compressed) + iokit_mapped + purgeable_nonvolatile + purgeable_nonvolatile_compressed + page_table. File-backed (external) pages are not a term — [Apple Developer Forums thread 111551](https://developer.apple.com/forums/thread/111551)
- xnu's own test asserts that mapping a file with MAP_SHARED does not change footprint — [xnu tests/vm_phys_footprint.c](https://git.saurik.com/apple/xnu.git/blob/0a7de7458d150b5d4dffc935ba399be265ef0a1a:/tests/vm_phys_footprint.c)
- xnu memorystatus documentation lists a separate kill reason for excessive file-backed memory pressure (file-cache thrashing), distinct from the per-process footprint limit (search-result summary only; page blocked on fetch) — [xnu doc/vm/memorystatus_kills.md](https://cs.iossec.tech/xnu/latest/source/doc/vm/memorystatus_kills.md)
- LiteRT/XNNPack (Aug 2024, Pixel 8 Pro; Gemma 2B, Phi2): the earlier packed-weight cache lived in anonymous memory, which "incurs swapping to disk in case of memory pressure"; the file-backed mmap cache avoids that, roughly halves LLM time-to-first-token, and lets processes share pages ("each process' virtual address space maps to the same physical memory pages") — [Google Developers Blog, Streamlining LLM Inference at the Edge with TFLite](https://developers.googleblog.com/en/streamlining-llm-inference-at-the-edge-with-tflite)
- LiteRT-LM reports a ~2.58 GB Gemma 4 E2B model running with a 607 MB physical memory footprint on Apple mobile CPUs using XNNPACK weight caching (i.e. mapped weights excluded from footprint) — [Google Developers Blog, LiteRT-LM](https://developers.googleblog.com/en/blazing-fast-on-device-genai-with-litert-lm/)
- Prima.cpp paper (2025): reclaimable page cache is included in footprint numbers but "can be freed instantly", so it does not represent true pressure; runtimes that pin weights (exo, dllama) raised memory pressure by over 50% on some devices while mmap-based llama.cpp stayed low — [Prima.cpp, arXiv 2504.08791](https://arxiv.org/html/2504.08791v2)
- mzCache (arXiv, Sep 2026; Galaxy S25+, OnePlus 12; Qwen3-0.6B, EXAONE-4.0-1.2B): under multitasking the OS evicts weights and KV cache; motivating example TTFT ~0.8 s to ~16 s; in a 45-minute, ten-round stress test at 32k context the "OS Paging" baseline was killed every round, and the Low-Memory Killer killed mzCache in 4/10 rounds when it evicted only ~15 points of memory vs 0/10 at ~25 points; weights+KV can occupy 5-7 GB on a 12 GB phone — [mzCache, arXiv 2609.01338](https://www.alphaxiv.org/abs/2609.01338)
- Android 16 KB guidance: on 16 KB kernels a page with one live object stays resident or goes to ZRAM whole; `MADV_DONTNEED`/`MADV_FREE` are the recommended way to return cached anonymous buffers while keeping the address range — [Android: Support 16 KB page sizes](https://developer.android.com/guide/practices/page-sizes)
- mlx-lm wires model and cache memory (needs macOS 15+); for models large relative to RAM it suggests raising the `iogpu.wired_limit_mb` sysctl — [mlx-lm README](https://raw.githubusercontent.com/ml-explore/mlx-lm/HEAD/README.md)
- Bug report: `mlx_lm.server` calls `mx.set_wired_limit(max_recommended_working_set_size)` (~75% of RAM); wired memory cannot be swapped or compressed, so the system could not reclaim after KV growth — [mlx-lm issue 883](https://github.com/ml-explore/mlx-lm/issues/883)

### Inferences
- For a read-only weights file MAP_SHARED and MAP_PRIVATE behave the same until something writes; MAP_PRIVATE only matters if the engine patches weights in place (each touched page becomes anonymous dirty, counts in footprint, and needs zram). Use `PROT_READ` + shared and never write.
- iOS: clean mapped weights do not count against the jetsam per-process footprint limit, so mmap is the only way to hold a model larger than the app limit; the risk moves to (a) eviction when backgrounded and (b) file-cache-thrashing kills / stalls if the hot set exceeds free RAM. iOS has no swap for apps, so anonymous weight copies (dequantized buffers, Metal/GPU copies) are fully charged.
- macOS: anonymous memory goes to the compressor then swap; quantized weights compress poorly, so anonymous weight copies are expensive to evict while mapped ones are free to drop. MLX's wired GPU buffers are the opposite design point (fast, unevictable).
- Android: clean file pages are reclaimed by kswapd before lmkd kills; anonymous pages go to zram at CPU cost. The mzCache result shows that leaving everything to OS paging on a busy phone still ends in LMK kills once KV cache (anonymous) grows, so the engine should cap anonymous usage itself.
- Page-cache sharing means two processes (or app + extension) mapping the same GGUF pay for the pages once.

### Gaps
- Could not fetch xnu `memorystatus_kills.md` text (bot-blocked); exact wording and thresholds of the file-backed-thrashing kill are unconfirmed.
- No primary Apple statement found that the jetsam per-process limit compares exactly `phys_footprint`; supported only by the footprint(1) wording and xnu ledger definition.
- Android lmkd thresholds/PSI settings and zram sizing per device class were not researched; no primary source collected.
- Whether MLX loads safetensors via mmap or read() into Metal buffers was not confirmed from source.

## 2. Paging advice and control: madvise, fadvise, mlock, MAP_POPULATE, THP, 16 KB pages; what engines call

### Takeaway
The useful toolkit is small: `MADV_RANDOM` on sparse tables, batched `MADV_WILLNEED` on pages about to be read, `MADV_POPULATE_READ` (Linux 5.14+) or a touch loop for warm-up, `mlock`/`MLOCK_ONFAULT` where limits allow, and `MADV_DONTNEED`/`MADV_PAGEOUT`/`MADV_COLD` to shed. llama.cpp's 2026 code shows the measured payoff: random advice alone cut residency from 100% to 4.4% but tripled runtime; adding batched WILLNEED restored full speed.

### Cited Findings
- `MADV_RANDOM`: "Expect page references in random order" (readahead less useful). `MADV_SEQUENTIAL`: pages read ahead aggressively and may be freed soon after access. `MADV_WILLNEED`: read pages ahead; errors EIO (would exceed max RSS), ENOMEM — [madvise(2)](https://man7.org/linux/man-pages/man2/madvise.2.html)
- `MADV_DONTNEED` cannot be applied to locked or VM_PFNMAP pages (EINVAL) — [madvise(2)](https://man7.org/linux/man-pages/man2/madvise.2.html)
- `MADV_COLD` (Linux 5.4): deactivates pages, nondestructive, makes them likelier reclaim targets. `MADV_PAGEOUT` (5.4): reclaims now; anonymous pages are swapped, dirty file pages written back. Both EINVAL on locked/hugetlb/PFNMAP ranges and may be ignored for some pages — [madvise(2)](https://man7.org/linux/man-pages/man2/madvise.2.html)
- `MADV_FREE` (4.5) applies only to private anonymous pages; EINVAL on file or MAP_SHARED ranges, so it is not a tool for mapped weights — [madvise(2)](https://man7.org/linux/man-pages/man2/madvise.2.html)
- `MADV_POPULATE_READ` (5.14): prefaults page tables for reading without the access; unlike MAP_POPULATE it "does not hide errors" and returns an error instead of raising SIGBUS (EFAULT, EINVAL, ENOMEM, EHWPOISON) — [madvise(2)](https://man7.org/linux/man-pages/man2/madvise.2.html)
- `MADV_HUGEPAGE` for file-backed memory since 5.4, but non-tmpfs file mappings "must not be open for write and must be executable"; `MADV_COLLAPSE` (6.1) is a synchronous best-effort collapse supporting file-backed pages, faults non-resident pages in first, ENOMEM if no hugepage available — [madvise(2)](https://man7.org/linux/man-pages/man2/madvise.2.html)
- `mlock`: all pages in the range "are guaranteed to be resident in RAM" on return. `mlock2(MLOCK_ONFAULT)` (Linux 4.4, glibc 2.27) locks resident pages now and others as they fault. Unprivileged processes are capped by RLIMIT_MEMLOCK (since 2.6.9); errors ENOMEM (limit exceeded), EPERM, EAGAIN. Locks are not inherited across fork and drop on execve. Address is rounded down to a page boundary on Linux — [mlock(2)](https://man7.org/linux/man-pages/man2/mlock.2.html)
- llama.cpp POSIX path (Nov 2026 master): Linux-only `posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL)`; `MAP_POPULATE` added only on Linux and only `if (prefetch && lazy_ranges.empty())`; `POSIX_MADV_WILLNEED` over the non-lazy part of `[0, min(size, prefetch))`; `POSIX_MADV_RANDOM` on each lazy range, or on the whole mapping when `numa` is set (which also forces prefetch = 0); `POSIX_MADV_DONTNEED` is not used; `unmap_fragment` uses `munmap` on page-aligned sub-ranges to drop tensors moved to a GPU — [llama-mmap.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-mmap.cpp)
- llama.cpp `llama_prefetch`: `madvise(addr, size, MADV_WILLNEED)` on Linux and Apple over merged ranges; one `PrefetchVirtualMemory` call on Windows — [llama-mmap.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-mmap.cpp)
- llama.cpp mlock: `mlock(addr, size)` grown in page-granular increments; after first failure no further attempts; on ENOMEM it checks `getrlimit(RLIMIT_MEMLOCK)` and prints "Try increasing RLIMIT_MEMLOCK ('ulimit -l' as root)", or on Apple a hint about `vm.user_wire_limit` sysctls — [llama-mmap.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-mmap.cpp)
- llama.cpp also has a direct-I/O read path: `open(..., O_RDONLY | O_DIRECT)`, alignment from `st_blksize`, fallback to buffered I/O on EFAULT/EINVAL/EIO (EIO fallback added 19 Nov 2026, PR #32545) — [llama-mmap.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-mmap.cpp); [llama.cpp commit history for the file](https://github.com/ggml-org/llama.cpp/commits/master/src/llama-mmap.cpp)
- llama.cpp commit (27 Aug 2026, "opt-in random-access mmap advice for host-resident gather tables", env `LLAMA_MMAP_RANDOM`): the loader's default "POSIX_FADV_SEQUENTIAL, MAP_POPULATE and a whole-file POSIX_MADV_WILLNEED ... are right for streaming the file once into buffers and wrong for whatever stays mapped afterwards". Random advice is applied only after all tensors are read so the load keeps sequential readahead. Measured cold, IQ1_S, `-c 512 --chunks 60`, mean of 3: default 35.3 s / 26.82 GiB resident (100%); advice only 104.5 s / 1.19 GiB (4.4%); advice + batched prefetch 34.2 s / 1.19 GiB (4.4%); perplexity identical — [llama.cpp commit 95da4ba](https://github.com/ggml-org/llama.cpp/commit/95da4ba86065dda8659981a508dfb52d8c3f1032)
- Follow-ups landed upstream: `llama_prefetch_rows` (PR #29599, 30 Sep 2026) and `llama_prefetch()` split into merge and prefetch steps (PR #30532, 15 Oct 2026) — [llama.cpp commit history for llama-mmap.cpp](https://github.com/ggml-org/llama.cpp/commits/master/src/llama-mmap.cpp)
- ExecuTorch `MmapDataLoader` has `MlockConfig` with default `UseMlock`, plus `UseMlockIgnoreErrors` and no-mlock; header notes that mlock "typically loads all of the pages immediately"; the file stays open for the loader's lifetime — [ExecuTorch mmap_data_loader.h (0.3.0 copy)](https://rust-digger.code-maven.com/src/executorch-sys-0.3.0/cpp/executorch/extension/data_loader/mmap_data_loader.h)
- LiteRT/XNNPack: packed weights are written to a cache file on first run (`weight_cache_file_path`) and mmapped afterwards; duplicate weights are deduplicated — [Google Developers Blog (Aug 2024)](https://developers.googleblog.com/en/streamlining-llm-inference-at-the-edge-with-tflite)
- Android: 16 KB page support begins with Android 15; Google Play requires 16 KB support for updates from 1 Feb 2027 for apps targeting API 35+; never hardcode `PAGE_SIZE` (undefined in NDK r27+ 16 KB mode), use `getpagesize()` / `sysconf(_SC_PAGESIZE)`; review `mmap` and other APIs needing page-aligned arguments; 16 KB devices use slightly more memory, with 3.16% faster app launch under memory pressure on average — [Android: Support 16 KB page sizes](https://developer.android.com/guide/practices/page-sizes)

### Inferences
- A from-scratch engine should treat load-time and steady-state advice as two phases, as llama.cpp now does: sequential readahead while copying/validating, then per-tensor-class advice on what stays mapped.
- ExecuTorch's default of mlock-everything is the wrong default for partial residency; `MLOCK_ONFAULT` over the hot dense range is the closer fit on Linux, and it also blocks `MADV_DONTNEED/COLD/PAGEOUT` on that range (EINVAL), so lock only what must never leave.
- Transparent huge pages are not practically available for a read-only data-file mapping of weights on ext4/f2fs (the man page's executable requirement), so TLB reach comes from 16 KB base pages (Apple, Android 15+ devices, Pi 5 default kernel UNVERIFIED), or from copying hot weights into anonymous THP memory at the cost of losing clean-page semantics.
- All offsets and lengths passed to madvise/mlock must be aligned with the runtime page size; on 16 KB systems a 32-byte-aligned GGUF tensor boundary shares up to 16 KB with its neighbour, so hot/cold advice leaks across tensor edges unless the file is laid out page-aligned.
- UNVERIFIED background: Android's default RLIMIT_MEMLOCK for apps is small (commonly cited 64 KB), iOS mlock is limited and not a supported way to pin large regions, and macOS limits wiring via `vm.user_wire_limit`/`vm.global_user_wire_limit`. Assume mlock is usable only on Linux SBCs and macOS; on phones rely on touching plus avoiding pressure.
- UNVERIFIED background: on Darwin `MADV_WILLNEED`, `MADV_RANDOM`, `MADV_SEQUENTIAL`, `MADV_DONTNEED`, `MADV_FREE` exist, plus `MADV_FREE_REUSABLE`/`MADV_PAGEOUT`; `MADV_POPULATE_READ`, `MADV_COLD`, `MAP_POPULATE`, `mlock2` are Linux-only. Darwin's `F_RDADVISE` / `F_RDAHEAD` fcntls are the file-descriptor readahead equivalents of `posix_fadvise`.

### Gaps
- No source-level confirmation collected for MLX (mmap vs read into Metal buffers) or MNN (which syscalls it uses for its flash-backed embedding; the paper does not mention mmap).
- LiteRT-LM's handling of the `.litertlm` file itself on Android (mmap or read) was not confirmed from source.
- No measurement found of `MADV_POPULATE_READ` vs touch-loop vs `MAP_POPULATE` warm-up times on phone flash.
- Default page size on Raspberry Pi OS kernels (16 KB on Pi 5) not confirmed from a primary source in this session.
- Darwin madvise(2) man page not fetched; flag list above is from background knowledge.

## 3. Cost of a page fault vs a resident read: storage latency, throughput, expected tokens/sec

### Takeaway
Dense weights must be read in full every token, so non-resident dense weights cap decode speed at (storage throughput) / (bytes of weights per token): about three orders of magnitude between DRAM and SD card. Only sparse tensors and one-time loads are tolerable from storage.

### Cited Findings
- MNN-LLM paper (2025, Xiaomi 14): LPDDR5X bandwidth "approximately 58 GB/s"; UFS 4.0 "about 450 MB/s to 3 GB/s"; DRAM "19 to 130 times faster than Flash" — [MNN-LLM, arXiv 2506.10443](https://arxiv.org/html/2506.10443)
- Same paper: one Qwen2-7B layer's qkv+MLP parameters are 178.83 MB, which LPDDR5X loads in about 3 ms; the paper assumes 1 GB/s flash for its prefetch budget — [MNN-LLM, arXiv 2506.10443](https://arxiv.org/html/2506.10443)
- llama.cpp gather-table commit: with `MADV_RANDOM` and no prefetch, each gather "serializes one NVMe latency"; run time went from 35.3 s to 104.5 s for 60 chunks of 512 tokens with 16 gathers per token — [llama.cpp commit 95da4ba](https://github.com/ggml-org/llama.cpp/commit/95da4ba86065dda8659981a508dfb52d8c3f1032)
- Raspberry Pi official storage ratings: A2 microSD 5,000 IOPS 4 KB random read on Pi 5 (SDR104), 2,000 IOPS random write; official NVMe SSD 40k (256 GB) / 50k (512 GB) IOPS 4 KB random read — [CNX Software review, Nov 2024](https://www.cnx-software.com/2024/11/19/raspberry-pi-ssd-kit-and-class-a2-microsd-cards-review-with-raspberry-pi-5/)
- Third-party Pi 5 NVMe fio results vary widely: ~106k IOPS (PCIe Gen 2) and ~197k (Gen 3) random read in one review; ~215k at QD32 in another; a Pinedrive 2242 measured 61 MB/s iozone 4K random read (~15k IOPS) — [bret.dk official NVMe review](https://bret.dk/official-raspberry-pi-nvme-ssd-review/); [andrewbaker.ninja, Apr 2026](https://andrewbaker.ninja/2026/04/11/migrating-a-pi-5-wordpress-stack-from-sd-card-to-nvme/); [Jeff Geerling Pi PCI database](https://pipci.jeffgeerling.com/cards_m2/pinedrive-2242-nvme-ssd.html)
- Anecdotal llama.cpp reports when the model spills out of RAM: a 13B 4-bit model on a 16 GB M1 Pro fell to roughly 1 token per minute; another write-up cites a drop from 10+ to 1.5 tokens/s — [HF discussion](https://huggingface.co/eachadea/legacy-ggml-vicuna-13b-4bit/discussions/3); [popularai.org](https://www.popularai.org/p/why-ollama-and-llama-cpp-crawl-when-models-spill-into-ram-and-how-to-fix-it)
- Prima.cpp reports a 70B model at 674 ms/token across four home devices using page-cache-resident weights with under 6% memory pressure (cluster, not single edge device) — [Prima.cpp, arXiv 2504.08791](https://arxiv.org/html/2504.08791v2)

### Inferences
- Derived from the llama.cpp commit: (104.5 − 35.3) s / (60 × 512 × 16 gathers) is about 140 microseconds per serialized cold fault on that NVMe system. This is a whole-fault cost (kernel + device) at queue depth 1 and is the best measured per-fault figure found.
- Upper bound on decode speed when dense weights are not resident = sequential read rate / dense bytes per token. For 2 GB of 4-bit dense weights: UFS 4.0 at 1 GB/s gives about 0.5 tok/s (3 GB/s best case about 1.5 tok/s); Pi NVMe on one PCIe lane at roughly 400-800 MB/s (UNVERIFIED throughput) gives 0.2-0.4 tok/s; SD card at 5,000 IOPS × 4 KB = 20 MB/s random or roughly 90 MB/s sequential (UNVERIFIED) gives 0.01-0.05 tok/s. In DRAM the same pass is bounded by compute, not the 58 GB/s bandwidth.
- Partial non-residency scales linearly: if fraction f of the dense weights must be re-read per token, time per token grows by f × bytes / storage rate. Even 5% of 2 GB from 1 GB/s flash adds 100 ms per token, so dense layers must be fully resident for interactive use; only weights that are genuinely skipped (MoE experts, early-exit layers, sparse tables) can live on storage.
- Readahead turns faults into large sequential reads, so sequentially laid-out dense tensors approach device sequential speed; random 4 KB faults at QD1 on a phone or SD card are 10-100x worse per byte.
- 16 KB pages quarter the number of faults for the same bytes, and each fault reads at least 16 KB, which helps dense reads and wastes a little on sparse row lookups.

### Gaps
- No measured QD1 4 KB random-read latency for UFS 3.1/4.0 phone flash or eMMC was found; vendor pages give only sequential rates and unqualified IOPS.
- No measured minor-fault (page already in page cache, not yet mapped) cost on ARM phones was found; typical figures of 0.1-1 microsecond per 4 KB page are UNVERIFIED background.
- SD card sequential read throughput on Pi 5 and eMMC figures were not sourced.
- The single-device anecdotes for larger-than-RAM llama.cpp are forum reports, not controlled benchmarks.

## 4. Sparse-access tensors: embedding and lookup tables on storage vs resident

### Takeaway
Leaving embedding-style gather tables on flash is well supported: MNN-LLM reports ~15% DRAM saved for 0.014% added time, and llama.cpp measured 95.6% of a 26.8 GiB table kept out of RAM at no time cost once gathers are prefetched in a batch. Without prefetch the same change was 3x slower, which is the likely mechanism behind reports of decode slowdowns from mapped embeddings.

### Cited Findings
- MNN-LLM: Qwen2-7B embedding is 1.09 B of 7.07 B parameters (~15%); each decode step needs one row (~7 KB in bf16); UFS 4.0 read is "approximately 15 μs slower" than LPDDR5X for that row; storing the embedding in flash "adds only about 1.4 ‱ to the total inference time" and reduces DRAM by ~15%, about 2.18 GB for Qwen-7B in bf16 — [MNN-LLM, arXiv 2506.10443](https://arxiv.org/html/2506.10443)
- MNN-LLM also spills KV cache beyond a threshold to flash and prefetches it during the current layer's MLP and next layer's qkv phases; up to ~3 MB of KV per layer is hidden by compute at 1 GB/s, beyond which "each additional 1 K of length adds approximately 1 ms of delay" — [MNN-LLM, arXiv 2506.10443](https://arxiv.org/html/2506.10443)
- llama.cpp per-layer token embedding table (26.8 GiB at IQ4_NL, 16 gathers of ~90-170 bytes per token, spread across 16 regions): "Measured over 4.75M gathers, no two consecutive gathers land on the same 4 KiB page", so readahead is useless and default behaviour caches the whole table "to serve about 4% of itself" — [llama.cpp commit 95da4ba](https://github.com/ggml-org/llama.cpp/commit/95da4ba86065dda8659981a508dfb52d8c3f1032)
- Same commit, three-way measurement: default 35.3 s at 100% resident; `MADV_RANDOM` only 104.5 s at 4.4% resident; `MADV_RANDOM` + one batched `POSIX_MADV_WILLNEED` over all row pages for the ubatch (indices are known before the graph runs) 34.2 s at 4.4% resident — [llama.cpp commit 95da4ba](https://github.com/ggml-org/llama.cpp/commit/95da4ba86065dda8659981a508dfb52d8c3f1032)
- The mechanism is now generic upstream as lazy ranges (excluded from load-time prefetch and marked `POSIX_MADV_RANDOM`) and `llama_prefetch_rows` — [llama-mmap.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-mmap.cpp); [commit history](https://github.com/ggml-org/llama.cpp/commits/master/src/llama-mmap.cpp)
- mzCache observes on real phones that under multitasking the OS evicts LLM memory and restoring it from storage dominates first-response latency (illustrative 0.8 s to 16 s) — [mzCache, arXiv 2609.01338](https://www.alphaxiv.org/abs/2609.01338)

### Inferences
- The two results are consistent rather than contradictory: flash-backed tables are free when (a) the row pages are requested ahead of use and overlap with compute, and (b) recently used rows stay in page cache. They cost one synchronous storage latency per row per token when the kernel has reclaimed the pages and nothing prefetches, which is exactly the "advice only" row (3x slower). An Android decode slowdown under reclaim pressure fits case (b) failing: a hot-token working set that would be a few MB gets evicted alongside everything else because clean file pages are the cheapest thing for kswapd to take.
- MNN's 15 microsecond figure is optimistic next to the ~140 microseconds per cold gather implied by llama.cpp's NVMe measurement; MNN's number looks like a bandwidth-derived estimate for 7 KB rather than a measured QD1 fault. Budget 100-300 microseconds per cold row on good flash, milliseconds on SD.
- Design rule for a Rust engine: map gather tables separately (or as a page-aligned region), `Advice::Random` after load, compute all row indices for the batch first, issue `advise_range(WillNeed)` for those pages before running layer 0, and optionally keep a small anonymous LRU of hot rows so decode never depends on page-cache survival. A single-token decode has one embedding row (7 KB, 1-2 pages), so the prefetch can be issued as soon as the previous token is sampled.
- Row size vs page size matters: a 7 KB row straddles 2-3 4 KB pages or 1-2 16 KB pages; aligning rows to page boundaries is not worth the file growth, but aligning the table start is.
- Tied input/output embeddings break this: if the LM head reuses the table as a dense matmul, the whole table is read every token and must be resident.

### Gaps
- The specific Android measurement that found a decode slowdown from mapped embeddings under reclaim pressure was not located in this session (searched; found only mzCache and unmeasured blog posts). The reconciliation above is an inference, not a sourced explanation.
- MNN's implementation details (mmap vs pread for the flash embedding, any caching of hot rows) were not confirmed from the repository.
- No measurement found for flash-backed embeddings on eMMC or SD-card devices.

## 5. Layer-by-layer streaming for models larger than RAM

### Takeaway
Load-compute-evict works but runs at seconds per token because every token re-reads the whole model from storage; it is usable for batch/offline jobs, not interaction. The viable 2026 variants overlap the next layer's load with the current layer's compute, or exploit models where most weights are skipped per token.

### Cited Findings
- AirLLM claims 70B models on a single 4 GB GPU without quantization, distillation or pruning; the project publishes peak-memory figures but no reproducible tokens/sec table — [AirLLM on PyPI](https://pypi.org/project/airllm/3.1.0/); [wavect.io analysis](https://wavect.io/blog/airllm-layer-wise-inference-low-vram/)
- Community-reported AirLLM speeds: roughly 5-35 seconds per token for 70B from NVMe, about 0.07 tokens/s on a MacBook, below 0.1 token/s from SATA SSD (secondary sources, not controlled) — [dev.to article](https://dev.to/arshtechpro/airllm-runs-a-70b-model-on-a-4gb-gpu-its-true-and-thats-not-the-interesting-part-hha); [bestllmfor.com guide](https://bestllmfor.com/guide/airllm-70b-gpu-4gb-verite-limites/)
- llama.cpp with mmap runs a model larger than RAM by letting the kernel page weights in and out; reports range from ~1 token per minute (13B on 16 GB Mac, 2023) to "slow but works"; MoE models are far more tolerant because only some expert weights are read per token (a 671B DeepSeek R1 report of over 2 tok/s without GPU on a large-RAM server is cited in the same threads) — [HF discussion](https://huggingface.co/eachadea/legacy-ggml-vicuna-13b-4bit/discussions/3); [r/LocalLLaMA thread mirror](https://redlib.ssps.io/r/LocalLLaMA/comments/1idseqb/deepseek_r1_671b_over_2_toksec_without_gpu_on/ma1v086)
- llama.cpp PR #21067 (blog dated 28 Apr 2026) overlaps computing layer n with transferring layer n+1's weights; transfer latency is fully hidden when compute time Cn exceeds transfer time Tn+1, and the benefit grows with ubatch size and KV depth; for MoE it is comparable at ubatch 512 and "much better" at 1024/2048 (numbers only in graphs) — [Aman's blog: Prefetching weights in llama.cpp](https://am17an.bearblog.dev/prefetching-weights-in-llamacpp/)
- MNN-LLM uses the same idea for KV: prefetch from flash during the previous phase's compute — [MNN-LLM, arXiv 2506.10443](https://arxiv.org/html/2506.10443)
- mzCache splits weights per transformer layer into separately evictable buffers, evicts from the last layer backward and restores from the first missing layer forward, overlapping restore with prefill; 2.1-5.5x lower TTFT than storage-backed partial offload; overlap ablation 1.10x / 1.41x / 1.61x — [mzCache, arXiv 2609.01338](https://www.alphaxiv.org/abs/2609.01338)

### Inferences
- Streaming tokens/sec is bounded by storage rate / model bytes (Section 3): a 4 GB quantized model on a 4 GB-RAM Pi from NVMe at ~500 MB/s is about 0.1 tok/s at best; from SD card about 0.01-0.02 tok/s. This matches the AirLLM order of magnitude.
- Streaming amortizes over batch: one pass over the layers can process many tokens (prefill, or many sequences), so tokens per byte read rises with batch size. It is reasonable for prompt ingestion, embedding jobs and offline scoring, and unreasonable for token-by-token decode.
- The implementable form in a mapped engine is not AirLLM's load/free cycle but a sliding window: `WILLNEED` layer n+1 while computing layer n, and `MADV_DONTNEED` (or `PAGEOUT`/`COLD` on Linux) layer n−1, so peak resident weights stay near two layers and reads are sequential.
- Evicting last-layers-first (mzCache) keeps early layers warm so restoration overlaps with compute from layer 0; the same ordering applies to which layers to shed first under pressure.

### Gaps
- No controlled tokens/sec measurement of AirLLM or of llama.cpp larger-than-RAM on a phone or Raspberry Pi was found.
- Numbers for PR #21067 are only in graphs and target GPU transfer, not storage paging.

## 6. Working-set control: keeping hot weights resident, warm-up, file layout, measuring residency

### Takeaway
Residency control is mostly indirect: lay the file out so hot dense weights are contiguous and page-aligned, warm them once, lock where the OS allows, and actively shed cold ranges so the kernel's reclaim does not choose for you. Measure with mincore/smaps on Linux and Android and with footprint/vmmap on Apple.

### Cited Findings
- llama.cpp applies advice per range (lazy ranges vs prefetch ranges) and aligns/clamps each range to page boundaries in a helper before calling `posix_madvise` — [llama-mmap.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-mmap.cpp)
- The llama.cpp commit reports residency as GiB and percent of the mapping (26.82 GiB / 100% vs 1.19 GiB / 4.4%), i.e. residency of the file mapping is the tracked metric — [llama.cpp commit 95da4ba](https://github.com/ggml-org/llama.cpp/commit/95da4ba86065dda8659981a508dfb52d8c3f1032)
- `MLOCK_ONFAULT` suits large mappings where only part is touched; `mlock` guarantees residency on return — [mlock(2)](https://man7.org/linux/man-pages/man2/mlock.2.html)
- `MADV_COLD` marks a range as a preferred reclaim target without discarding it; `MADV_PAGEOUT` reclaims immediately — [madvise(2)](https://man7.org/linux/man-pages/man2/madvise.2.html)
- Apple's `footprint` tool reports Dirty, Swapped/compressed, Clean, Reclaimable and Wired per region; mapped weights appear as Clean — [footprint(1)](https://keith.github.io/xcode-man-pages/footprint.1.html)
- Perfetto's Android memory guide is the reference for per-process RSS breakdown (file vs anon vs swap) on Android — [Perfetto: Debugging memory usage on Android](https://perfetto.dev/docs/case-studies/memory)
- Mobile LLM file traces show three I/O patterns: a one-time sequential scan at initialization, a persistent hot set (tokenizer, metadata, indices), and recurring loop accesses over the weight files; the paper derives cache sizing from loop size, hot-set coverage and storage bandwidth (Mathematics 13(22):3689, Nov 2025; abstract only) — [Kim, Lee, Bahn 2025](https://pure.ewha.ac.kr/en/publications/rethinking-io-caching-for-large-language-model-inference-on-resou/)
- Prima.cpp defines LLM memory pressure as change in mem_available / mem_total, explicitly excluding reclaimable page cache — [Prima.cpp, arXiv 2504.08791](https://arxiv.org/html/2504.08791v2)
- mzCache: making the engine choose what to evict (per-layer weights, 256-token KV chunks) survived a stress test in which pure OS paging was killed every round — [mzCache, arXiv 2609.01338](https://www.alphaxiv.org/abs/2609.01338)

### Inferences
- The "recurring loop" pattern means LRU page reclaim treats every dense weight page as equally recent once per token; a loop larger than available RAM thrashes completely rather than degrading gracefully. The engine must make the loop fit (shed whole tensors) rather than rely on the kernel to pick victims.
- Suggested file layout for a custom format or a rewritten GGUF: header and metadata; then hot dense tensors in execution order (layer 0..N, within a layer in call order) starting on a 16 KB boundary; then cold/sparse tensors (embedding table, per-layer lookup tables, rarely used adapters or experts) in their own 16 KB-aligned region. 16 KB alignment is valid for 4 KB systems too, and costs at most 16 KB per aligned tensor.
- Warm-up options in order of preference: Linux `MADV_POPULATE_READ` (returns errors, no SIGBUS), else `MADV_WILLNEED` followed by a one-byte-per-page touch loop on a background thread, else a dummy forward pass. On Apple platforms only WILLNEED + touch is available.
- Shedding options: `MADV_DONTNEED` on a shared file mapping drops the process's mapping of the pages (RSS drops immediately) but the pages may stay in page cache; `MADV_PAGEOUT` actually reclaims; `posix_fadvise(POSIX_FADV_DONTNEED)` on the fd targets the page cache (UNVERIFIED detail from background knowledge).
- Measurement: Linux/Android `mincore(2)` over the mapping gives per-page residency (page-cache presence for file mappings); `/proc/self/smaps` (or `smaps_rollup`) gives Rss/Pss and Private_Clean vs Shared_Clean per VMA; major faults from `getrusage(RUSAGE_SELF).ru_majflt` or `/proc/self/stat`; system pressure from `/proc/pressure/memory`. Apple: `mincore` exists, `task_info(TASK_VM_INFO).phys_footprint` for the jetsam-relevant number, `footprint`/`vmmap` externally. These API details are from background knowledge and were not re-verified against man pages in this session.
- A per-token major-fault counter is the cheapest production signal that hot weights have been evicted; a jump in ru_majflt between tokens should trigger re-warm or a reduction in the resident plan.

### Gaps
- No published measurement was found comparing tensor orderings (execution order vs name order) for cold-start or steady-state fault rates.
- mincore(2), proc(5) smaps and Darwin task_info details were not fetched; treat the measurement API notes as UNVERIFIED.
- The full text of the Mathematics 2025 buffer-cache paper (sizing formulas, measured hit rates) was not accessible.

## 7. Rust specifics: memmap2 APIs, platform coverage, safety, existing Rust projects

### Takeaway
memmap2 0.9.12 covers the portable advice set safely and exposes destructive advice through `unsafe` unchecked calls, but several flags needed for partial residency (COLD, PAGEOUT, MLOCK_ONFAULT, Darwin-specific flags) require direct `libc::madvise`/`libc::mlock2` calls on the mapping's pointer.

### Cited Findings
- memmap2 0.9.12 `Mmap` methods: `unsafe fn map(file) -> io::Result<Mmap>`, `fn map_if_safe(file) -> Result<Mmap, MapIfSafeError>`, `fn advise(&self, Advice)`, `fn advise_range(&self, Advice, offset: usize, len: usize)`, `unsafe fn unchecked_advise(&self, UncheckedAdvice)`, `unsafe fn unchecked_advise_range(&self, UncheckedAdvice, offset, len)`, `fn lock(&self)`, `fn unlock(&self)`, `unsafe fn remap(&mut self, new_len, RemapOptions)` (Linux only), `make_mut`. advise/lock family is Unix-only — [memmap2 Mmap docs](https://docs.rs/memmap2/latest/memmap2/struct.Mmap.html)
- `Advice` variants: Normal, Random, Sequential, WillNeed (portable Unix); Linux-only DontFork, DoFork, Mergeable, Unmergeable, HugePage, NoHugePage, DontDump, DoDump, HwPoison, PopulateRead (5.14), PopulateWrite (5.14); `Advice::is_supported()` is a Linux-only runtime check — [memmap2 Advice docs](https://docs.rs/memmap2/latest/memmap2/enum.Advice.html)
- `UncheckedAdvice` variants shown on docs.rs (Linux build): DontNeed (`MADV_DONTNEED`), Free (`MADV_FREE`, Linux 4.5+ and Darwin), Remove (`MADV_REMOVE`, Linux). They are unsafe because the effect is conceptually a write to the mapping: the caller must ensure no borrows of the mapping are active while the kernel changes page contents — [memmap2 UncheckedAdvice docs](https://docs.rs/memmap2/latest/memmap2/enum.UncheckedAdvice.html)
- File-backed map constructors are `unsafe` "because of the potential for Undefined Behavior (UB) using the map if the underlying file is subsequently modified"; applications must use permissions, locks or unlinked files to prevent it — [memmap2 Mmap docs](https://docs.rs/memmap2/latest/memmap2/struct.Mmap.html)
- `MADV_POPULATE_READ` reports failure as an error instead of SIGBUS, unlike touching pages or MAP_POPULATE — [madvise(2)](https://man7.org/linux/man-pages/man2/madvise.2.html)
- An `mlxrs` crate (0.1.0) wraps MLX's process-global wired-memory limit, returning the prior limit so it can be restored — [mlxrs wired.rs on docs.rs](https://docs.rs/crate/mlxrs/0.1.0/source/src/memory/wired.rs)

### Inferences
- For a read-only shared file mapping, `UncheckedAdvice::DontNeed` does not change observable contents (pages are re-read from the same file), so holding `&[u8]` borrows across it is sound in practice as long as the file is immutable; the `unsafe` contract is written for the anonymous/private case. Document that invariant at the call site.
- Not exposed by the docs.rs (Linux x86_64) page and therefore to be called through `libc::madvise(mmap.as_ptr() as *mut _, len, flag)`: `MADV_COLD`, `MADV_PAGEOUT`, `MADV_COLLAPSE`, Darwin `MADV_FREE_REUSABLE`/`MADV_PAGEOUT`, plus `libc::mlock2(..., MLOCK_ONFAULT)`, `libc::mincore`, `libc::posix_fadvise`, and Darwin `fcntl(F_RDADVISE)`. Whether memmap2 has Darwin-cfg variants for some of these was not visible on the Linux-built docs (UNVERIFIED).
- `advise_range` takes byte offsets relative to the mapping; align offset down and length up to `sysconf(_SC_PAGESIZE)` yourself, and map from file offset 0 (or a page-multiple offset) so tensor file offsets equal mapping offsets.
- Truncation hazard: if the weights file is truncated or replaced in place while mapped, reads beyond the new EOF raise SIGBUS, which Rust cannot catch as an error. Mitigations: open read-only from an app-private directory, never rewrite a model in place (write new file then rename), validate file length against header at open, and on Linux prefer `PopulateRead` for warm-up so I/O errors surface as `io::Error`. An I/O error on flash during a later fault is still a SIGBUS.
- `Mmap::lock()` is plain `mlock` over the whole map; for partial pinning call `libc::mlock`/`mlock2` on sub-ranges and expect ENOMEM under RLIMIT_MEMLOCK on phones.
- Keep one `Mmap` for the whole file plus a table of (offset, len, class) per tensor, rather than one mapping per tensor: fewer VMAs, and advice ranges can be merged (llama.cpp merges ranges before prefetch).

### Gaps
- No Rust inference project implementing explicit partial residency (per-tensor advice, prefetch of gather rows, eviction) was found in this session; candle, burn, mistral.rs and similar were not checked at source level. Treat as unknown rather than absent.
- memmap2's Darwin/iOS/Android-specific cfg variants were not verified (docs.rs page is built for x86_64 Linux only).
- SIGBUS-on-truncation is standard POSIX mmap behaviour but was not cited from mmap(2) in this session.

## 8. Safetensors and GGUF layout facts that affect residency

### Takeaway
Neither format gives page-aligned tensors by default: GGUF aligns tensor data to `general.alignment` (default 32 bytes), safetensors guarantees no alignment at all. Both allow a writer to choose order and padding, so a converter can produce page-aligned, access-ordered files that standard readers still accept (GGUF via a larger `general.alignment`, safetensors via header whitespace padding for the buffer start only).

### Cited Findings
- GGUF v3 header: magic `GGUF` (4 bytes, uint32), version uint32 (3), tensor count uint64, metadata KV count uint64, then metadata KVs, then tensor infos, then padding, then tensor data — [GGUF spec](https://raw.githubusercontent.com/ggml-org/ggml/master/docs/gguf.md)
- `general.alignment` is a uint32 that "must be a multiple of 8"; "If the alignment is not specified, assume it is 32" — [GGUF spec](https://raw.githubusercontent.com/ggml-org/ggml/master/docs/gguf.md)
- Each tensor offset "is relative to `tensor_data`, not to the start of the file" and "Must be a multiple of ALIGNMENT"; the file is padded with 0x00 to the next multiple of `general.alignment`, including between tensors and after the header section — [GGUF spec](https://raw.githubusercontent.com/ggml-org/ggml/master/docs/gguf.md)
- Header fields and arrays are written sequentially without alignment; little-endian by default; `mmap` compatibility is a stated design goal; the spec says nothing about page size — [GGUF spec](https://raw.githubusercontent.com/ggml-org/ggml/master/docs/gguf.md)
- Safetensors: first 8 bytes are an unsigned little-endian u64 N (header size); next N bytes are a UTF-8 JSON header beginning with `{`, which "MAY be trailing padded with whitespace (0x20)"; the rest is the byte buffer — [safetensors README](https://raw.githubusercontent.com/huggingface/safetensors/main/README.md)
- Safetensors `data_offsets` are relative to the beginning of the byte buffer (not the file), end-exclusive; header limited to 100 MB; "The byte buffer needs to be entirely indexed, and cannot contain holes"; little-endian, C order — [safetensors README](https://raw.githubusercontent.com/huggingface/safetensors/main/README.md)
- Safetensors makes no general alignment guarantee and does not specify tensor order in the buffer; readers must not rely on key order; "On CPU, if the file is already in cache, then it can truly be zero-copy"; lazy loading of a subset of tensors is supported — [safetensors README](https://raw.githubusercontent.com/huggingface/safetensors/main/README.md)

### Inferences
- GGUF: because tensor_data itself starts at a multiple of ALIGNMENT from the file start and offsets are multiples of ALIGNMENT, writing a file with `general.alignment = 16384` makes every tensor start on a 16 KB (and 4 KB) file boundary, which is what madvise/mlock need. Cost is up to 16 KB padding per tensor (a few MB for a few hundred tensors). Stock GGUF files with alignment 32 will have every tensor boundary mid-page.
- GGUF tensor order in the data section is whatever the writer emitted; converters typically emit in model traversal order, with `token_embd` near the start (UNVERIFIED, converter-dependent). A re-writer can reorder freely since readers locate tensors by offset.
- Safetensors: the "no holes" rule forbids padding between tensors, so per-tensor page alignment is impossible unless tensor sizes happen to be page multiples; only the start of the byte buffer can be aligned (by padding the header with spaces so that 8 + N is a page multiple). The reference writer's ordering (commonly described as sorted by dtype alignment then name) was not confirmed in the README (UNVERIFIED). For partial residency, convert safetensors to a page-aligned private format or GGUF at install time rather than mapping it directly.
- With 32-byte alignment, per-tensor advice still works if ranges are rounded inward (align start up, end down) for shedding and outward for prefetch, so a shared boundary page is never evicted on behalf of a cold neighbour while its hot neighbour needs it.
- Absolute file offset of a tensor = offset of tensor_data (GGUF) or 8 + N (safetensors) plus the stored offset; compute this once and store absolute, page-rounded ranges in the tensor table.

### Gaps
- Actual tensor emission order of `convert_hf_to_gguf.py` and of the safetensors Python/Rust writer was not verified from source.
- Whether llama.cpp tooling offers a documented flag to write GGUF with page-sized `general.alignment` was not checked.
