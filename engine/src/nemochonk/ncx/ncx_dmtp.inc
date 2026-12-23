// ncx_dmtp.inc - DMTP-5 speculative decoding on top of the ncx engine (included by ncx_main.cu, inside the anonymous namespace).
// Algorithm = the pack's reference `speculative_generate_dmtp5` (04_dmtp5_export_7gates_and_r2.py), with the verification done as ONE
// batched trunk forward of [y_cur, drafts...] and a GDP state rollback instead of sequential T=1 steps:
//   Pass 1: MTP block on (y_cur, h_cur) -> d0 through the 32K MXFP4 draft head
//   Pass 2: 4 parallel LoRA slots on (d0, h_cur) -> up to 4 more drafts (LiteTree top-8 bilinear rescoring, D-Cut confidence gate)
//   verify: trunk over [y_cur, d0..], accept the longest matching prefix, emit the first mismatching target token as the bonus.

static inline float h_silu(float x) { return x / (1.0f + std::exp(-x)); }
static inline float h_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline ncx::MtpLmHeadView make_lm_view(const QLin& w) {
    ncx::MtpLmHeadView v;
    v.code = w.code;
    v.q = w.q;
    v.sc = w.sc;
    v.raw = w.raw;
    v.hi = w.hi;
    v.sd = w.sd;
    v.su = w.su;
    v.bf = w.bf;
    return v;
}

static inline bool lm_head_supported_by_proxy(const QLin& w) {
    if (w.code == ncx::C_S8_K) return w.q != nullptr && w.sc != nullptr;
    if (w.code == ncx::C_S4_K) return w.raw != nullptr && w.sd != nullptr && w.su != nullptr;
    if (w.code == ncx::C_S3_K) return w.raw != nullptr && w.hi != nullptr && w.sd != nullptr && w.su != nullptr;
    if (w.code == ncx::C_MXFP4) return w.raw != nullptr && w.hi != nullptr;
    return w.bf != nullptr;
}

bool Engine::load_dmtp(const std::string& path) {
    Mtp& m = mtp;
    std::string err;
    if (!m.pack.open(path, err)) { std::fprintf(stderr, "dmtp5 open: %s\n", err.c_str()); return false; }
    if (!m.pack.read_sec1(err)) { std::fprintf(stderr, "dmtp5 read: %s\n", err.c_str()); return false; }
    // MTP-owned stream + cuBLAS on `device`. When the block runs on a second card the trunk
    // engine keeps its own device-0 resources, so load_dmtp owns these instead of reusing st/cb.
    if (m.device != 0) {
        DeviceGuard g(m.device);
        CK(cudaStreamCreateWithFlags(&m.s_mtp, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&m.s_mtp2, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&m.ev_mtp_fork, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&m.ev_mtp_join, cudaEventDisableTiming));
        if (cublasCreate(&m.cb_mtp) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "dmtp5: cublasCreate on device %d failed\n", m.device);
            return false;
        }
        cublasSetStream(m.cb_mtp, m.s_mtp);
    } else {
        m.s_mtp = st;
        m.cb_mtp = cb;
    }
    m.verify_overlap = m.device != 0 && (!std::getenv("NCX_MTP_VERIFY_OVERLAP") || std::atoi(std::getenv("NCX_MTP_VERIFY_OVERLAP")) != 0);
    m.verify_staged = false;
    if (m.device != 0) {
        CK(cudaStreamCreateWithFlags(&m.s_verify, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&m.ev_verify, cudaEventDisableTiming));
    }
    double t0 = now_s();
    size_t fb_before = 0, tb_before = 0;
    { DeviceGuard g_mem(m.device); ncx_mem_info(&fb_before, &tb_before); }
    const size_t used_before = tb_before - fb_before;

    const double budget_gib = (m.device == 0 && vram_cap_gib > 0 ? std::min(vram_cap_gib, tb_before / 1073741824.0) : tb_before / 1073741824.0);
    m.hot_experts = default_mtp_hot_experts(budget_gib);
    // A dedicated drafter does not steal slots from the trunk's expert pool. All 512 experts take only
    // ~1.06 GiB including MTP state on sm86, so use them when the remote card has ample free memory.
    if (m.device != 0 && !std::getenv("NCX_MTP_HOT_EXPERTS") && fb_before >= ((size_t)2 << 30)) m.hot_experts = NEXP;
    m.router_mode = std::getenv("NCX_MTP_ROUTER_MODE") ? std::atoi(std::getenv("NCX_MTP_ROUTER_MODE")) : 0;
    m.lora_enabled = std::getenv("NCX_MTP_LORA") && std::atoi(std::getenv("NCX_MTP_LORA")) != 0;
    m.lora_mode = std::getenv("NCX_MTP_LORA_MODE") ? std::atoi(std::getenv("NCX_MTP_LORA_MODE")) : 0;
    m.lora_scale = std::getenv("NCX_MTP_LORA_SCALE") ? (float)std::atof(std::getenv("NCX_MTP_LORA_SCALE")) : 1.0f;
    m.topk = std::getenv("NCX_MTP_TOPK") ? std::max(1, std::min(TOPK, std::atoi(std::getenv("NCX_MTP_TOPK"))))
                                         : ((m.hot_experts >= NEXP || m.router_mode == 1) ? TOPK : 6);
    {
        int w_req = std::getenv("NCX_MTP_WINDOW") ? std::atoi(std::getenv("NCX_MTP_WINDOW"))
                                                  : ((arch.vram_bytes >= (size_t)36 << 30) ? 16384 : 8192);
        w_req = std::max(1024, std::min(32768, w_req));
        int wp2 = 1024;
        while ((wp2 << 1) <= w_req) wp2 <<= 1;
        m.W_mtp = wp2;
    }

    // Remote first cut uses <=8-row native GEMV chunks, avoiding the process-global device-0 PP workspace.
    m.scratch_rows = std::max(8, std::min(Tmax, 128));
    if (m.device != 0) m.scratch_rows = 8;
    const size_t T = (size_t)m.scratch_rows;
    const size_t mtp_wscratch = std::max({(size_t)H * (2 * H), (size_t)H * (ATT_HEADS * ATT_HD), (size_t)IDIM * H});
    m.sc.alloc(m.device, T, emb_row_bytes, mtp_wscratch);
    m.sc.fill_constants(pack.e8p);

    int n_loaded_exp = 0;
    size_t mtp_exp_bytes = 0;
    { MtpComputeScope g_blk(*this);  // MTP upload/decode/weights/KV/experts on `device`
    P = &m.pack;
    m.norm_e = up_bf16("mtp_norm_e.weight", 1, H);
    m.norm_h = up_bf16("mtp_norm_h.weight", 1, H);
    m.norm_out = up_bf16("mtp_norm.weight", 1, H);
    // Split mtp_linear [H, 2*H] into W_e [H, H] and W_h [H, H] in-place on GPU (zero extra steady VRAM!)
    {
        QLin lin_full = up_q("mtp_linear.weight", H, 2 * H);
        if (!lin_full.q || !lin_full.sc) {
            std::fprintf(stderr, "dmtp5: expected S8_K mtp_linear.weight\n");
            return false;
        }
        m.lin_e.N = H; m.lin_e.K = H; m.lin_e.code = ncx::C_S8_K; m.lin_e.fwht = lin_full.fwht;
        m.lin_h.N = H; m.lin_h.K = H; m.lin_h.code = ncx::C_S8_K; m.lin_h.fwht = lin_full.fwht;
        m.lin_e.q = dalloc<int8_t>((size_t)H * H);
        m.lin_e.sc = dalloc<float>((size_t)H * (H / 64));
        m.lin_h.q = dalloc<int8_t>((size_t)H * H);
        m.lin_h.sc = dalloc<float>((size_t)H * (H / 64));
        ncx::launch_split_q8_cols(lin_full.q, lin_full.sc, m.lin_e.q, m.lin_e.sc, m.lin_h.q, m.lin_h.sc, H, H, m.s_mtp);
        CK(cudaStreamSynchronize(m.s_mtp));
        CK(cudaFree(lin_full.q));
        CK(cudaFree(lin_full.sc));
    }
    Layer& l = m.l;
    const std::string p = "mtp_layers.0.";
    l.mixer = 2;
    l.ffn = 2;
    l.attn_norm = up_bf16(p + "attention_norm.weight", 1, H);
    Dsa& d = l.dsa;
    d.wq = up_q(p + "attention.wq.weight", ATT_HEADS * ATT_HD, H);
    d.wk = up_bf16(p + "attention.wk.weight", ATT_HD, H);
    d.wv = up_bf16(p + "attention.wv.weight", ATT_HD, H);
    d.wo = up_q(p + "attention.wo.weight", H, ATT_HEADS * ATT_HD);
    // Indexer-free MTP: skip all 7 attention.indexer.* tensors and full max_ctx BF16 kc/vc/ikc;
    // allocate bounded power-of-2 symmetric-INT8 NoPE KV ring instead (~4 MiB @ 8K, ~8 MiB @ 16K).
    m.kc_i8 = dalloc<int8_t>((size_t)m.W_mtp * ATT_HD, &bytes_state);
    m.vc_i8 = dalloc<int8_t>((size_t)m.W_mtp * ATT_HD, &bytes_state);
    m.ks_f32 = dalloc<float>((size_t)m.W_mtp, &bytes_state);
    m.vs_f32 = dalloc<float>((size_t)m.W_mtp, &bytes_state);
    m.d_ring_meta = dalloc<ncx::MtpRingMeta>(1, &bytes_state);
    CK(cudaMallocHost(&m.h_ring_meta, sizeof(ncx::MtpRingMeta)));
    l.ffn_norm = up_bf16(p + "ffn_norm.weight", 1, H);
    l.sc_norm = up_bf16(p + "shortcut_moe_pre_norm.weight", 1, H);
    l.gate = up_bf16(p + "gate.weight", NEXP, H);
    l.router_bias = up_f32(p + "router_biases", NEXP);
    l.down = up_bf16(p + "routed_expert_down_proj.weight", LAT, H);
    l.up = up_bf16(p + "routed_expert_up_proj.weight", H, LAT);
    l.sh_w1 = up_q(p + "shared_experts.w1.weight", IDIM, H);
    l.sh_w2 = up_q(p + "shared_experts.w2.weight", H, IDIM);
    if (m.lora_enabled) {
        m.d_slot_pos = up_bf16("dmtp5.slot_pos_emb", 4, H);
        m.d_lora_A = up_bf16("dmtp5.lora_A", 4 * 64, 2 * H);
        m.d_lora_B = up_bf16("dmtp5.lora_B", 4 * H, 64);
        m.d_lora_h = dalloc<bf16>((size_t)4 * H);
        m.d_lora_z = dalloc<float>((size_t)4 * 64);
    }
    // The legacy chained path omits these adapters and repeatedly runs mtp_layers.0. The native
    // parallel path above uses the pack's actual BF16 continuation weights and adds only ~6.2 MiB.
    {
        if (m.pack.experts.size() != (size_t)NEXP) {
            std::fprintf(stderr, "dmtp5: expected %d experts, found %zu\n", NEXP, m.pack.experts.size());
            return false;
        }
        std::vector<ncx::ExpDesc> tab((size_t)NEXP, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
        std::vector<uint8_t> h_mask((size_t)NEXP, 0);
        if (m.hot_experts < NEXP) {
            std::vector<int> order((size_t)NEXP);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                return m.pack.experts[(size_t)a].p_hit > m.pack.experts[(size_t)b].p_hit;
            });
            std::vector<int> keep;
            keep.reserve((size_t)m.hot_experts);
            for (int i : order) {
                if ((int)keep.size() >= m.hot_experts) break;
                const ncx::Expert& x = m.pack.experts[(size_t)i];
                if (x.c1 == ncx::C_MXFP4 && x.c2 == ncx::C_MXFP4) keep.push_back(i);
            }
            if ((int)keep.size() < m.hot_experts) {
                std::vector<uint8_t> seen_e((size_t)NEXP, 0);
                for (int e : keep) seen_e[(size_t)e] = 1;
                for (int i : order) {
                    if ((int)keep.size() >= m.hot_experts) break;
                    if (!seen_e[(size_t)i]) keep.push_back(i);
                }
            }
            size_t tot = 0;
            std::vector<size_t> offs(keep.size());
            for (size_t k = 0; k < keep.size(); ++k) {
                offs[k] = tot;
                tot += ((size_t)m.pack.experts[(size_t)keep[k]].bytes + 255u) & ~(size_t)255u;
            }
            m.d_sec4 = dalloc<uint8_t>(tot, &bytes_experts);
            mtp_exp_bytes = tot;
            std::vector<uint8_t> hb;
            for (size_t k = 0; k < keep.size(); ++k) {
                const int e = keep[k];
                const ncx::Expert& x = m.pack.experts[(size_t)e];
                hb.resize(x.bytes);
                if (!m.pack.pread_all(hb.data(), x.off, x.bytes)) { std::fprintf(stderr, "dmtp5 hot expert read failed\n"); return false; }
                CK(cudaMemcpy(m.d_sec4 + offs[k], hb.data(), x.bytes, cudaMemcpyHostToDevice));
                uint16_t fl = x.flags;
                if (x.c1 == ncx::C_MXFP4) fl &= (uint16_t)~1u;
                if (x.c2 == ncx::C_MXFP4) fl &= (uint16_t)~2u;
                tab[(size_t)e].base = m.d_sec4 + offs[k];
                tab[(size_t)e].w2off = x.w2off;
                tab[(size_t)e].c1 = x.c1;
                tab[(size_t)e].c2 = x.c2;
                tab[(size_t)e].flags = fl;
                h_mask[(size_t)e] = 1;
            }
            n_loaded_exp = (int)keep.size();
            m.d_res_mask = dalloc<uint8_t>((size_t)NEXP, &bytes_experts);
            CK(cudaMemcpy(m.d_res_mask, h_mask.data(), (size_t)NEXP, cudaMemcpyHostToDevice));
        } else {
            const uint64_t n4 = m.pack.sec_len[4];
            m.d_sec4 = dalloc<uint8_t>((size_t)n4, &bytes_experts);
            mtp_exp_bytes = (size_t)n4;
            const size_t CH = 128ull << 20;
            std::vector<uint8_t> hb;
            for (uint64_t o = 0; o < n4; o += CH) {
                const size_t n = (size_t)std::min<uint64_t>(CH, n4 - o);
                hb.resize(n);
                if (!m.pack.pread_all(hb.data(), m.pack.sec_off[4] + o, n)) { std::fprintf(stderr, "dmtp5 expert read failed\n"); return false; }
                CK(cudaMemcpy(m.d_sec4 + o, hb.data(), n, cudaMemcpyHostToDevice));
            }
            for (size_t i = 0; i < tab.size(); ++i) {
                const ncx::Expert& x = m.pack.experts[i];
                uint16_t fl = x.flags;
                if (x.c1 == ncx::C_MXFP4) fl &= (uint16_t)~1u;
                if (x.c2 == ncx::C_MXFP4) fl &= (uint16_t)~2u;
                tab[i].base = m.d_sec4 + (x.off - m.pack.sec_off[4]);
                tab[i].w2off = x.w2off;
                tab[i].c1 = x.c1;
                tab[i].c2 = x.c2;
                tab[i].flags = fl;
            }
            n_loaded_exp = NEXP;
            m.d_res_mask = nullptr;
        }
        m.d_exp = dalloc<ncx::ExpDesc>(tab.size());
        CK(cudaMemcpy(m.d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
    }
    if (d_stage) { CK(cudaFree(d_stage)); d_stage = nullptr; stage_cap = 0; }  // MTP-local upload scratch
    }  // end MtpComputeScope: back on device 0 for the proxy head (which reads the target lm_head)
    P = &pack;
    // Build the 15.47 MiB L2-resident 2-bit unshrunk proxy draft head (16,384 Base + 512 Dynamic Context)
    // directly from target lm_head (S8_K, S4_K, S3_K, MXFP4, or BF16; replaces the 192 MiB BF16 32K draft head!).
    {
        if (!lm_head_supported_by_proxy(lm_head)) {
            std::fprintf(stderr, "dmtp5 proxy head: unsupported target lm_head format (code=%d)\n", lm_head.code);
            return false;
        }
        const ncx::Json* lay = pack.manifest.get("section2_layout");
        const ncx::Json* ji = lay ? lay->get("draft32k_ids_i32") : nullptr;
        if (!ji) { std::fprintf(stderr, "trunk pack has no draft32k_ids_i32\n"); return false; }
        const uint64_t oi = pack.sec_off[2] + (uint64_t)ji->get("offset")->i64();
        m.ids32k.resize(32768);
        if (!pack.pread_all(m.ids32k.data(), oi, 32768 * 4)) return false;

        m.in_sub.assign((size_t)VOCAB, 0);
        m.ctx_ids.assign((size_t)Mtp::PROXY_CTX, -1);
        std::vector<int32_t> base_toks;
        base_toks.reserve((size_t)Mtp::PROXY_BASE);
        // Priority 1: all Tekken control/tool/ASCII/code tokens (< 5096) present in draft32k
        for (int32_t id : m.ids32k) {
            if (id >= 0 && id < 5096 && !m.in_sub[(size_t)id] && (int)base_toks.size() < Mtp::PROXY_BASE) {
                m.in_sub[(size_t)id] = 1;
                base_toks.push_back(id);
            }
        }
        // Priority 2: remaining tokens from draft32k up to 16,384
        for (int32_t id : m.ids32k) {
            if (id >= 0 && id < VOCAB && !m.in_sub[(size_t)id] && (int)base_toks.size() < Mtp::PROXY_BASE) {
                m.in_sub[(size_t)id] = 1;
                base_toks.push_back(id);
            }
        }
        while ((int)base_toks.size() < Mtp::PROXY_BASE) base_toks.push_back(-1);

        m.d_dvocab = dalloc<int32_t>((size_t)Mtp::PROXY_ROWS, &bytes_trunk);
        m.d_proxy_codes = dalloc<uint4>((size_t)Mtp::PROXY_TILES * 48 * 32, &bytes_trunk);
        m.d_proxy_scales = dalloc<__half2>((size_t)Mtp::PROXY_TILES * 48 * 32, &bytes_trunk);
        m.d_proxy_xrot = dalloc<float>((size_t)H);
        m.d_proxy_act = dalloc<ncx::MtpActBlk32>(96);
        m.d_proxy_tm = dalloc<float>((size_t)Mtp::PROXY_TILES);
        m.d_proxy_tz = dalloc<float>((size_t)Mtp::PROXY_TILES);
        m.d_proxy_cval = dalloc<float>((size_t)Mtp::PROXY_TILES * 4);
        m.d_proxy_crow = dalloc<int32_t>((size_t)Mtp::PROXY_TILES * 4);
        m.d_ctx_rows = dalloc<int32_t>((size_t)Mtp::PROXY_CTX);
        m.d_ctx_toks = dalloc<int32_t>((size_t)Mtp::PROXY_CTX);
        CK(cudaMallocHost(&m.h_ctx_rows, (size_t)Mtp::PROXY_CTX * sizeof(int32_t)));
        CK(cudaMallocHost(&m.h_ctx_toks, (size_t)Mtp::PROXY_CTX * sizeof(int32_t)));
        m.d_proxy_out = dalloc<ncx::MtpProxyResult>(1);
        CK(cudaMallocHost(&m.h_proxy_out, sizeof(ncx::MtpProxyResult)));

        // Initialize unused context slots to -1 and pack all 16,384 base rows straight from lm_head.q/sc
        CK(cudaMemsetAsync(m.d_dvocab + Mtp::PROXY_BASE, 0xFF, (size_t)Mtp::PROXY_CTX * sizeof(int32_t), st));
        int32_t* d_base_toks = nullptr;
        CK(cudaMalloc(&d_base_toks, (size_t)Mtp::PROXY_BASE * sizeof(int32_t)));
        CK(cudaMemcpyAsync(d_base_toks, base_toks.data(), (size_t)Mtp::PROXY_BASE * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        ncx::launch_mtp_proxy_pack_rows(make_lm_view(lm_head), nullptr, d_base_toks, Mtp::PROXY_BASE,
                                        m.d_dvocab, m.d_proxy_codes, m.d_proxy_scales, st);
        CK(cudaStreamSynchronize(st));
        CK(cudaFree(d_base_toks));
    }
    // Keep the complete draft head on the remote card when the target uses S8_K. Besides the small
    // 2-bit proxy tables, exact top-64 rescore reads output.weight; copy that immutable S8_K matrix
    // as well so no draft step needs the trunk device, its stream, or a cross-card hidden round trip.
    m.remote_proxy = m.device != 0 && lm_head.code == ncx::C_S8_K && lm_head.q && lm_head.sc &&
                     std::getenv("NCX_MTP_REMOTE_PROXY") && std::atoi(std::getenv("NCX_MTP_REMOTE_PROXY")) != 0;
    if (m.remote_proxy) {
        {
            DeviceGuard g(m.device);
            m.r_dvocab = mc_alloc<int32_t>((size_t)Mtp::PROXY_ROWS);
            m.r_proxy_codes = mc_alloc<uint4>((size_t)Mtp::PROXY_TILES * 48 * 32);
            m.r_proxy_scales = mc_alloc<__half2>((size_t)Mtp::PROXY_TILES * 48 * 32);
            m.r_lm_q = mc_alloc<int8_t>((size_t)VOCAB * H);
            m.r_lm_sc = mc_alloc<float>((size_t)VOCAB * (H / 64));
            m.r_proxy_xrot = mc_alloc<float>((size_t)H);
            m.r_proxy_act = mc_alloc<ncx::MtpActBlk32>(96);
            m.r_proxy_tm = mc_alloc<float>((size_t)Mtp::PROXY_TILES);
            m.r_proxy_tz = mc_alloc<float>((size_t)Mtp::PROXY_TILES);
            m.r_proxy_cval = mc_alloc<float>((size_t)Mtp::PROXY_TILES * 4);
            m.r_proxy_crow = mc_alloc<int32_t>((size_t)Mtp::PROXY_TILES * 4);
            m.r_proxy_out = mc_alloc<ncx::MtpProxyResult>(1);
        }
        std::vector<uint8_t> bounce((size_t)64 << 20);
        auto clone_to_remote = [&](const void* src, void* dst, size_t bytes) {
            for (size_t off = 0; off < bytes;) {
                const size_t n = std::min(bounce.size(), bytes - off);
                CK(cudaMemcpy(bounce.data(), (const uint8_t*)src + off, n, cudaMemcpyDeviceToHost));
                {
                    DeviceGuard g(m.device);
                    CK(cudaMemcpy((uint8_t*)dst + off, bounce.data(), n, cudaMemcpyHostToDevice));
                }
                off += n;
            }
        };
        clone_to_remote(m.d_dvocab, m.r_dvocab, (size_t)Mtp::PROXY_ROWS * sizeof(int32_t));
        clone_to_remote(m.d_proxy_codes, m.r_proxy_codes, (size_t)Mtp::PROXY_TILES * 48 * 32 * sizeof(uint4));
        clone_to_remote(m.d_proxy_scales, m.r_proxy_scales, (size_t)Mtp::PROXY_TILES * 48 * 32 * sizeof(__half2));
        clone_to_remote(lm_head.q, m.r_lm_q, (size_t)VOCAB * H * sizeof(int8_t));
        clone_to_remote(lm_head.sc, m.r_lm_sc, (size_t)VOCAB * (H / 64) * sizeof(float));
    }
    m.pack.release_sec1();
    { DeviceGuard g_act(m.device);  // MTP activations + block scratch on `device`
    m.pe = dalloc<bf16>(T * H);
    m.ph = dalloc<bf16>(T * H);
    m.u0_e = dalloc<bf16>(T * H);
    m.u0 = dalloc<bf16>(T * H);
    m.u1 = dalloc<bf16>(T * H);
    m.out = dalloc<bf16>(T * H);
    m.h_prev = dalloc<bf16>(H);
    m.out_b = dalloc<bf16>(H);
    m.u0_anchor = dalloc<bf16>(H);
    m.x_attn_anchor = dalloc<bf16>(H);
    }
#if defined(STRATA_USE_HIP)
    // On HIP, MTP hipGraphs are ON by default (cuts ~105 WDDM/ROCm launches per draft cycle); dual-stream remains opt-in until A/B-proven per gen.
    if (const char* mg = std::getenv("NCX_MTP_GRAPH")) m.mtp_graphs_on = (std::atoi(mg) != 0);
    else m.mtp_graphs_on = use_graph && acfg.graphs && !(std::getenv("NCX_MTP_NO_GRAPH") && std::atoi(std::getenv("NCX_MTP_NO_GRAPH")) != 0);
    m.mtp_dual_stream = (st2 != nullptr) && (std::getenv("NCX_MTP_DUAL") && std::atoi(std::getenv("NCX_MTP_DUAL")) != 0);
#else
    m.mtp_graphs_on = use_graph && acfg.graphs && !(std::getenv("NCX_MTP_NO_GRAPH") && std::atoi(std::getenv("NCX_MTP_NO_GRAPH")) != 0);
    m.mtp_dual_stream = (st2 != nullptr) && !(std::getenv("NCX_MTP_NO_DUAL") && std::atoi(std::getenv("NCX_MTP_NO_DUAL")) != 0);
#endif
    // Zero-history compact verify-input buffers + single-launch 2D-grid gdp_commit descriptors (saves ~208 MiB VRAM)
    std::vector<ncx::GdpCommitDesc> cdesc;
    for (auto& L2 : L) {
        if (L2.mixer != 1) continue;
        Gdp& g = L2.gdp;
        if (!g.ver_fused) g.ver_fused = dalloc<bf16>((size_t)HIST_SLOTS * GDP_FUSED, &bytes_state);
        cdesc.push_back({g.ver_fused, g.q_conv, g.k_conv, g.v_conv, g.conv_w, g.A_log, g.dt_bias, g.ssm});
    }
    m.n_gdp_commit = (int)cdesc.size();
    m.d_gdp_commit = dalloc<ncx::GdpCommitDesc>(cdesc.size());
    CK(cudaMemcpy(m.d_gdp_commit, cdesc.data(), cdesc.size() * sizeof(ncx::GdpCommitDesc), cudaMemcpyHostToDevice));
    if (!d_amax_id) { d_amax_id = dalloc<int32_t>(8); d_amax_val = dalloc<float>(8); }
    m.d_hidden_stage = dalloc<bf16>(H);  // device-0 staging: MTP block's final hidden row for the proxy head
    m.dcut = acfg.dcut;
    m.depth_adaptive = m.device != 0 && std::getenv("NCX_MTP_DEPTH") == nullptr;
    m.depth_cap = m.depth_adaptive ? (m.hot_experts >= NEXP ? std::min(3, acfg.mtp_max_depth) : 1) : acfg.mtp_max_depth;
    m.depth_cycles = m.depth_drafted = m.depth_accepted = 0;
    m.loaded = true;
    size_t fb_after = 0, tb_after = 0;
    { DeviceGuard g_mem(m.device); ncx_mem_info(&fb_after, &tb_after); }
    const double mtp_delta_mib = ((double)(tb_after - fb_after) - (double)used_before) / 1048576.0;
    std::fprintf(stderr, "[ncx] DMTP-5 device %d loaded: %d/%d experts (%.1f MiB, top_k=%d, rmode=%d), 2b proxy %d+%d (%.1f MiB), INT8 KV ring W=%d (%.1f MiB), zero-history gdp_commit (%d GDP layers, %.1f MiB), device delta %.1f MiB (%.3f GiB) in %.1fs, local-head=%s\n",
                 m.device,
                 n_loaded_exp, NEXP, mtp_exp_bytes / 1048576.0, m.topk, m.router_mode, Mtp::PROXY_BASE, Mtp::PROXY_CTX,
                 ((double)Mtp::PROXY_TILES * 48.0 * 32.0 * 20.0) / 1048576.0, m.W_mtp,
                 ((size_t)m.W_mtp * (ATT_HD * 2 + 8)) / 1048576.0, m.n_gdp_commit,
                 (double)m.n_gdp_commit * HIST_SLOTS * GDP_FUSED * 2.0 / 1048576.0, mtp_delta_mib, mtp_delta_mib / 1024.0, now_s() - t0,
                 m.remote_proxy ? "on" : "off");
    return true;
}

void Engine::mtp_begin_request(const int* prompt, int n) {
    Mtp& m = mtp;
    if (!m.loaded) return;
    for (int i = 0; i < Mtp::PROXY_CTX; ++i) {
        if (m.ctx_ids[(size_t)i] >= 0) {
            m.in_sub[(size_t)m.ctx_ids[(size_t)i]] = 0;
            m.ctx_ids[(size_t)i] = -1;
        }
    }
    m.ctx_prompt_used = 0;
    m.ctx_reply_cursor = 0;
    m.pend_rows.clear();
    m.pend_toks.clear();
    CK(cudaMemsetAsync(m.d_dvocab + Mtp::PROXY_BASE, 0xFF, (size_t)Mtp::PROXY_CTX * sizeof(int32_t), st));
    if (m.remote_proxy) {
        DeviceGuard g(m.device);
        CK(cudaMemsetAsync(m.r_dvocab + Mtp::PROXY_BASE, 0xFF, (size_t)Mtp::PROXY_CTX * sizeof(int32_t), m.s_mtp));
        CK(cudaStreamSynchronize(m.s_mtp));
    }
    // Walk backwards from the end of the prompt to keep the latest <= 384 unique out-of-Tier-0 tokens
    for (int i = n - 1; i >= 0 && m.ctx_prompt_used < Mtp::PROXY_PROMPT; --i) {
        const int tok = prompt[i];
        if (tok < 0 || tok >= VOCAB || m.in_sub[(size_t)tok] != 0) continue;
        const int slot = m.ctx_prompt_used++;
        m.in_sub[(size_t)tok] = 2;
        m.ctx_ids[(size_t)slot] = tok;
        m.pend_rows.push_back(Mtp::PROXY_BASE + slot);
        m.pend_toks.push_back(tok);
    }
    mtp_flush_ctx();
}

void Engine::mtp_note_tokens(const int* toks, int n) {
    Mtp& m = mtp;
    if (!m.loaded) return;
    for (int i = 0; i < n; ++i) {
        const int tok = toks[i];
        if (tok < 0 || tok >= VOCAB || m.in_sub[(size_t)tok] != 0) continue;
        const int slot = Mtp::PROXY_PROMPT + (m.ctx_reply_cursor++ & (Mtp::PROXY_CTX - Mtp::PROXY_PROMPT - 1));
        if (m.ctx_ids[(size_t)slot] >= 0) m.in_sub[(size_t)m.ctx_ids[(size_t)slot]] = 0;
        m.in_sub[(size_t)tok] = 2;
        m.ctx_ids[(size_t)slot] = tok;
        m.pend_rows.push_back(Mtp::PROXY_BASE + slot);
        m.pend_toks.push_back(tok);
    }
}

void Engine::mtp_flush_ctx() {
    Mtp& m = mtp;
    if (!m.loaded || m.pend_rows.empty()) return;
    const int n = (int)std::min<size_t>(m.pend_rows.size(), (size_t)Mtp::PROXY_CTX);
    std::memcpy(m.h_ctx_rows, m.pend_rows.data(), (size_t)n * sizeof(int32_t));
    std::memcpy(m.h_ctx_toks, m.pend_toks.data(), (size_t)n * sizeof(int32_t));
    CK(cudaMemcpyAsync(m.d_ctx_rows, m.h_ctx_rows, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(m.d_ctx_toks, m.h_ctx_toks, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    ncx::launch_mtp_proxy_pack_rows(make_lm_view(lm_head), m.d_ctx_rows, m.d_ctx_toks, n,
                                    m.d_dvocab, m.d_proxy_codes, m.d_proxy_scales, st);
    if (m.remote_proxy) {
        // A proxy row is interleaved across its 32-token tile. Mirror only dirty tiles rather than
        // the whole 30.5 MiB table; a normal decode cycle touches one or a handful of these tiles.
        std::vector<int> tiles;
        for (int row : m.pend_rows) tiles.push_back(row / 32);
        std::sort(tiles.begin(), tiles.end());
        tiles.erase(std::unique(tiles.begin(), tiles.end()), tiles.end());
        constexpr size_t NT = 48 * 32;
        constexpr size_t CB = NT * sizeof(uint4), SB = NT * sizeof(__half2), IB = 32 * sizeof(int32_t);
        constexpr size_t CHUNK = CB + SB + IB;
        std::vector<uint8_t> stage(tiles.size() * CHUNK);
        {
            DeviceGuard g0(0);
            for (size_t i = 0; i < tiles.size(); ++i) {
                const int tile = tiles[i];
                uint8_t* dst = stage.data() + i * CHUNK;
                CK(cudaMemcpyAsync(dst, m.d_proxy_codes + (size_t)tile * NT, CB, cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(dst + CB, m.d_proxy_scales + (size_t)tile * NT, SB, cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(dst + CB + SB, m.d_dvocab + (size_t)tile * 32, IB, cudaMemcpyDeviceToHost, st));
            }
            CK(cudaStreamSynchronize(st));
        }
        {
            DeviceGuard g(m.device);
            for (size_t i = 0; i < tiles.size(); ++i) {
                const int tile = tiles[i];
                const uint8_t* src = stage.data() + i * CHUNK;
                CK(cudaMemcpyAsync(m.r_proxy_codes + (size_t)tile * NT, src, CB, cudaMemcpyHostToDevice, m.s_mtp));
                CK(cudaMemcpyAsync(m.r_proxy_scales + (size_t)tile * NT, src + CB, SB, cudaMemcpyHostToDevice, m.s_mtp));
                CK(cudaMemcpyAsync(m.r_dvocab + (size_t)tile * 32, src + CB + SB, IB, cudaMemcpyHostToDevice, m.s_mtp));
            }
            CK(cudaStreamSynchronize(m.s_mtp));
        }
    }
    m.pend_rows.clear();
    m.pend_toks.clear();
}

static int mtp_pointer_device(const void* p) {
    if (!p) return -1;
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    return a.device;
}

// Correctness-first cross-device BF16 copy. Pinned staging works with or without P2P and preserves
// every hidden bit. Synchronizing before host-buffer reuse is intentional for this remote-sync stage.
void Engine::mtp_copy_to_local(bf16* dst, const bf16* src, size_t rows) {
    Mtp& m = mtp;
    const size_t bytes = rows * H * sizeof(bf16);
    if (!bytes || dst == src) return;
    if (m.device == 0) { CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, st)); return; }
    if (rows > (size_t)m.scratch_rows) { std::fprintf(stderr, "mtp local copy: %zu rows > scratch %d\n", rows, m.scratch_rows); std::exit(2); }
    if (mtp_pointer_device(src) == m.device) {
        DeviceGuard g(m.device);
        CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, m.s_mtp));
        return;
    }
    CK(cudaMemcpyAsync(m.sc.h_hidden, src, bytes, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    {
        DeviceGuard g(m.device);
        CK(cudaMemcpyAsync(dst, m.sc.h_hidden, bytes, cudaMemcpyHostToDevice, m.s_mtp));
        CK(cudaStreamSynchronize(m.s_mtp));
    }
}

void Engine::mtp_copy_to_main(bf16* dst, const bf16* src, size_t rows) {
    Mtp& m = mtp;
    const size_t bytes = rows * H * sizeof(bf16);
    if (!bytes || dst == src) return;
    if (m.device == 0) { CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, st)); return; }
    if (rows > (size_t)m.scratch_rows) { std::fprintf(stderr, "mtp main copy: %zu rows > scratch %d\n", rows, m.scratch_rows); std::exit(2); }
    if (mtp_pointer_device(src) == 0) { CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, st)); return; }
    {
        DeviceGuard g(m.device);
        CK(cudaMemcpyAsync(m.sc.h_hidden, src, bytes, cudaMemcpyDeviceToHost, m.s_mtp));
        CK(cudaStreamSynchronize(m.s_mtp));
    }
    CK(cudaMemcpyAsync(dst, m.sc.h_hidden, bytes, cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
}

// d_final_h is complete before logits(). Copy the whole small verify window on an independent
// device-0 stream while the trunk stream computes logits and argmax. This does not predict n_acc:
// the accepted row is selected only after verification, so the greedy dependency graph is unchanged.
void Engine::mtp_prefetch_verify_hidden(int rows) {
    Mtp& m = mtp;
    m.verify_staged = false;
    if (!m.verify_overlap || rows <= 0 || rows > m.scratch_rows) return;
    CK(cudaEventRecord(m.ev_verify, st));
    CK(cudaStreamWaitEvent(m.s_verify, m.ev_verify, 0));
    CK(cudaMemcpyAsync(m.sc.h_verify, d_final_h, (size_t)rows * H * sizeof(bf16), cudaMemcpyDeviceToHost, m.s_verify));
    m.verify_staged = true;
}

// Finish the overlapped D2H, then stage all rows once on the drafter. The same device-local buffer
// backs both accepted-token catch-up and h_prev, avoiding two separate synchronous cross-card paths.
const bf16* Engine::mtp_stage_verify_hidden(int rows) {
    Mtp& m = mtp;
    if (!m.verify_staged) return d_final_h;
    CK(cudaStreamSynchronize(m.s_verify));
    {
        DeviceGuard g(m.device);
        CK(cudaMemcpyAsync(m.sc.hidden_in, m.sc.h_verify, (size_t)rows * H * sizeof(bf16), cudaMemcpyHostToDevice, m.s_mtp));
        CK(cudaStreamSynchronize(m.s_mtp));
    }
    m.verify_staged = false;
    return m.sc.hidden_in;
}

const bf16* Engine::mtp_local_hidden(const bf16* src, size_t rows) {
    if (mtp.device == 0) return src;
    mtp_copy_to_local(mtp.sc.hidden_in, src, rows);
    return mtp.sc.hidden_in;
}

void Engine::mtp_prepare_embedding(const int* ids, int rows) {
    Mtp& m = mtp;
    if (m.device == 0) { embed_rows(ids, rows); return; }
    // The quantized embedding table is already host-resident. Gather and decode it directly on the
    // drafter instead of H2D -> decode on device 0 -> D2H -> H2D for every draft token.
    for (int t = 0; t < rows; ++t)
        std::memcpy(m.sc.hemb_raw + (size_t)t * emb_row_bytes,
                    emb_host.data() + (size_t)ids[t] * emb_row_bytes, emb_row_bytes);
    DeviceGuard g(m.device);
    CK(cudaMemcpyAsync(m.sc.emb_raw, m.sc.hemb_raw, (size_t)rows * emb_row_bytes, cudaMemcpyHostToDevice, m.s_mtp));
    ncx::launch_decode_bf16(embed_t->code, m.sc.emb_raw, rows, H, embed_t->fwht, m.sc.e8p, m.sc.emb, m.s_mtp);
    if (std::getenv("NCX_MTP_DEBUG")) {
        CK(cudaStreamSynchronize(m.s_mtp));
        std::fprintf(stderr, "[mtp-debug] local embed rows=%d device=%d raw=%zu B/row\n", rows, m.device, emb_row_bytes);
    }
}

ncx::MtpProxyResult Engine::mtp_score_head(const bf16* h_row) {
    Mtp& m = mtp;
    mtp_flush_ctx();
    if (m.device != 0 && m.remote_proxy) {
        DeviceGuard g(m.device);
        ncx::MtpLmHeadView remote_lm = make_lm_view(lm_head);
        remote_lm.q = m.r_lm_q;
        remote_lm.sc = m.r_lm_sc;
        ncx::launch_mtp_proxy_head(h_row, lm_head.fwht, remote_lm,
                                   m.r_dvocab, m.r_proxy_codes, m.r_proxy_scales, Mtp::PROXY_TILES,
                                   m.r_proxy_xrot, m.r_proxy_act, m.r_proxy_tm, m.r_proxy_tz,
                                   m.r_proxy_cval, m.r_proxy_crow, m.r_proxy_out, m.s_mtp);
        CK(cudaMemcpyAsync(m.h_proxy_out, m.r_proxy_out, sizeof(ncx::MtpProxyResult), cudaMemcpyDeviceToHost, m.s_mtp));
        CK(cudaStreamSynchronize(m.s_mtp));
        return *m.h_proxy_out;
    }
    if (m.device != 0) {
        mtp_copy_to_main(m.d_hidden_stage, h_row, 1);
        h_row = m.d_hidden_stage;
    }
    ncx::launch_mtp_proxy_head(h_row, lm_head.fwht, make_lm_view(lm_head),
                               m.d_dvocab, m.d_proxy_codes, m.d_proxy_scales, Mtp::PROXY_TILES,
                               m.d_proxy_xrot, m.d_proxy_act, m.d_proxy_tm, m.d_proxy_tz,
                               m.d_proxy_cval, m.d_proxy_crow, m.d_proxy_out, st);
    CK(cudaMemcpyAsync(m.h_proxy_out, m.d_proxy_out, sizeof(ncx::MtpProxyResult), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    return *m.h_proxy_out;
}

// Single-row (N=1) CUDA-Graph-capturable MTP body:
//   - Split W_e / W_h parallel on (st, st2) with explicit u0 += u0_e (skipped when reuse_row=true)
//   - Dual-stream ShortcutMoE: st runs Attention + Shared Expert while st2 runs Hot-64 MXFP4 Routed Experts
//   - Fused 3-way residual + norm_out + 2-bit unshrunk proxy draft head + <=64 exact S8_K rescore
void Engine::mtp_step_graph_body(const bf16* h_in, bf16* h_out, bool reuse_row) {
    Mtp& m = mtp;
    MtpComputeScope compute_scope(*this);
    Layer& l = m.l;
    Dsa& d = l.dsa;
    const bool dual = m.mtp_dual_stream && (st2 != nullptr);
    const bool qlin_dual_ok = dual && (ncx::gemv_dm_supported(H) || (use_fused && ncx::gemv_fused_supported(H)));

    if (!reuse_row) {
        if (qlin_dual_ok) {
            CK(cudaEventRecord(ev_fork, st));
            std::swap(st, st2);
            CK(cudaStreamWaitEvent(st, ev_fork, 0));
            nc_rmsnorm_bf16(h_in, m.norm_h, m.ph, 1, H, EPS, st);
            qlin(m.lin_h, m.ph, 1, m.u0);
            CK(cudaEventRecord(ev_join, st));
            std::swap(st, st2);
            nc_rmsnorm_bf16(d_emb, m.norm_e, m.pe, 1, H, EPS, st);
            qlin(m.lin_e, m.pe, 1, m.u0_e);
            CK(cudaStreamWaitEvent(st, ev_join, 0));
        } else {
            nc_rmsnorm_bf16(d_emb, m.norm_e, m.pe, 1, H, EPS, st);
            nc_rmsnorm_bf16(h_in, m.norm_h, m.ph, 1, H, EPS, st);
            qlin(m.lin_e, m.pe, 1, m.u0_e);
            qlin(m.lin_h, m.ph, 1, m.u0);
        }
        nc_add_bf16(m.u0, m.u0_e, m.u0, H, st);
    }

    const bf16* u0_ptr = reuse_row ? m.u0_anchor : m.u0;
    const bf16* x_attn_ptr = reuse_row ? m.x_attn_anchor : d_normed;

    // Dual-stream ShortcutMoE: fork st2 for routed experts (reads u0_ptr -> sc_norm -> Hot-64 MXFP4)
    // concurrently with st (attn_norm -> INT8 NoPE MQA ring -> wo -> u1 -> ffn_norm -> shared expert).
    if (dual) {
        CK(cudaEventRecord(ev_fork, st));
        CK(cudaStreamWaitEvent(st2, ev_fork, 0));
        nc_rmsnorm_bf16(u0_ptr, l.sc_norm, d_shortcut, 1, H, EPS, st2);
        nc_bf16_linear_f32(cb, d_shortcut, l.gate, d_router, 1, NEXP, H, st2);
        ncx::launch_mtp_router_topk(d_router, l.router_bias, m.d_res_mask, d_topk_ids, d_topk_wts,
                                    1, NEXP, m.topk, ROUTED_SCALE, m.router_mode, st2);
        nc_bf16_linear(cb, d_shortcut, l.down, d_latent, 1, LAT, H, st2);
        ncx::launch_routed_experts(m.d_exp, d_topk_ids, d_topk_wts, d_latent, 1, m.topk, CLAMP, d_e8p, xs, d_zroute, st2);
        nc_rmsnorm_bf16(d_zroute, ones768, d_znorm, 1, LAT, EPS, st2);
        nc_bf16_linear(cb, d_znorm, l.up, d_routed_out, 1, H, LAT, st2);
        CK(cudaEventRecord(ev_join, st2));
    }

    if (!reuse_row) {
        nc_rmsnorm_bf16(u0_ptr, l.attn_norm, d_normed, 1, H, EPS, st);
        nc_bf16_linear(cb, d_normed, d.wk, d_dsa_k, 1, ATT_HD, H, st);
        nc_bf16_linear(cb, d_normed, d.wv, d_dsa_v, 1, ATT_HD, H, st);
        ncx::launch_mtp_kv_ring_append(d_dsa_k, d_dsa_v, m.kc_i8, m.vc_i8, m.ks_f32, m.vs_f32,
                                       m.d_ring_meta, 0, 1, m.W_mtp, st);
    }
    qlin(d.wq, x_attn_ptr, 1, d_dsa_q);
    ncx::launch_mtp_mqa_ring(d_dsa_q, m.kc_i8, m.vc_i8, m.ks_f32, m.vs_f32,
                             m.d_ring_meta, 0, 0, 1, m.W_mtp, 16, d_split_o, d_split_ml, d_dsa_o, st);
    qlin(d.wo, d_dsa_o, 1, d_mixer);
    nc_add_bf16(u0_ptr, d_mixer, m.u1, H, st);
    nc_rmsnorm_bf16(m.u1, l.ffn_norm, d_ffn_in, 1, H, EPS, st);
    qlin(l.sh_w1, d_ffn_in, 1, d_shared_inter);
    qlin_act(l.sh_w2, d_shared_inter, 1, d_shared_out);

    if (dual) {
        CK(cudaStreamWaitEvent(st, ev_join, 0));
    } else {
        nc_rmsnorm_bf16(u0_ptr, l.sc_norm, d_shortcut, 1, H, EPS, st);
        nc_bf16_linear_f32(cb, d_shortcut, l.gate, d_router, 1, NEXP, H, st);
        ncx::launch_mtp_router_topk(d_router, l.router_bias, m.d_res_mask, d_topk_ids, d_topk_wts,
                                    1, NEXP, m.topk, ROUTED_SCALE, m.router_mode, st);
        nc_bf16_linear(cb, d_shortcut, l.down, d_latent, 1, LAT, H, st);
        ncx::launch_routed_experts(m.d_exp, d_topk_ids, d_topk_wts, d_latent, 1, m.topk, CLAMP, d_e8p, xs, d_zroute, st);
        nc_rmsnorm_bf16(d_zroute, ones768, d_znorm, 1, LAT, EPS, st);
        nc_bf16_linear(cb, d_znorm, l.up, d_routed_out, 1, H, LAT, st);
    }

    ncx::launch_mtp_res3_rmsnorm(m.u1, d_shared_out, d_routed_out, m.norm_out, h_out, 1, H, EPS, st);
    if (m.device == 0) {
        ncx::launch_mtp_proxy_head(h_out, lm_head.fwht, make_lm_view(lm_head),
                                   m.d_dvocab, m.d_proxy_codes, m.d_proxy_scales, Mtp::PROXY_TILES,
                                   m.d_proxy_xrot, m.d_proxy_act, m.d_proxy_tm, m.d_proxy_tz,
                                   m.d_proxy_cval, m.d_proxy_crow, m.d_proxy_out, st);
    } else if (m.remote_proxy) {
        ncx::MtpLmHeadView remote_lm = make_lm_view(lm_head);
        remote_lm.q = m.r_lm_q;
        remote_lm.sc = m.r_lm_sc;
        ncx::launch_mtp_proxy_head(h_out, lm_head.fwht, remote_lm,
                                   m.r_dvocab, m.r_proxy_codes, m.r_proxy_scales, Mtp::PROXY_TILES,
                                   m.r_proxy_xrot, m.r_proxy_act, m.r_proxy_tm, m.r_proxy_tz,
                                   m.r_proxy_cval, m.r_proxy_crow, m.r_proxy_out, st);
    }
}

// Execute one Fast Partial-MTP draft step (graph-captured, 0 mid-draft CPU syncs):
//   step_kind 0: Pass 1 from (tok, h_prev) -> out
//   step_kind 1: Pass 1 reusing precomputed anchor (u0_anchor, x_attn_anchor) -> out
//   step_kind >= 2 (even): Depth 2,4,6 chained from (prev_tok, out) -> out_b (g_chain_ab)
//   step_kind >= 3 (odd):  Depth 3,5,7 chained from (prev_tok, out_b) -> out (g_chain_ba)
ncx::MtpProxyResult Engine::mtp_draft_step(const int* tok_or_null, int cell_pos, int step_kind) {
    Mtp& m = mtp;
    if (pp_on) pp_end();
    mtp_flush_ctx();
    const bool reuse_row = (step_kind == 1);
    const bool ab = (step_kind >= 2 && (step_kind & 1) == 0);
    const bool ba = (step_kind >= 3 && (step_kind & 1) == 1);
    const bf16* h_in = (step_kind == 0) ? m.h_prev : (ab ? m.out : (ba ? m.out_b : nullptr));
    bf16* h_out = ab ? m.out_b : m.out;
    cudaGraphExec_t* ge = (step_kind == 0) ? &m.g_step0
                        : (step_kind == 1) ? &m.g_reuse
                        : ab               ? &m.g_chain_ab
                                           : &m.g_chain_ba;
    if (!reuse_row) {
        mtp_prepare_embedding(tok_or_null, 1);
        m.mpos_lo = std::max(m.mpos_lo, cell_pos + 1 - m.W_mtp);
        m.ring_max_written = std::max(m.ring_max_written, cell_pos + 1);
    }
    m.h_ring_meta->pos = cell_pos;
    m.h_ring_meta->pos_lo = m.mpos_lo;
    m.h_ring_meta->n_tiles = Mtp::PROXY_TILES;
    m.h_ring_meta->pad = 0;
    if (m.device != 0) {
        DeviceGuard g(m.device);
        CK(cudaMemcpyAsync(m.d_ring_meta, m.h_ring_meta, sizeof(ncx::MtpRingMeta), cudaMemcpyHostToDevice, m.s_mtp));
    } else {
        CK(cudaMemcpyAsync(m.d_ring_meta, m.h_ring_meta, sizeof(ncx::MtpRingMeta), cudaMemcpyHostToDevice, st));
    }
    if (m.mtp_graphs_on) {
        if (m.device != 0) {
            DeviceGuard g_graph(m.device);
            if (!*ge) {
                CK(cudaStreamSynchronize(m.s_mtp));
                cudaGraph_t g = nullptr;
                CK(cudaStreamBeginCapture(m.s_mtp, cudaStreamCaptureModeThreadLocal));
                mtp_step_graph_body(h_in, h_out, reuse_row);
                CK(cudaStreamEndCapture(m.s_mtp, &g));
                CK(cudaGraphInstantiate(ge, g, 0));
                CK(cudaGraphDestroy(g));
            }
            CK(cudaGraphLaunch(*ge, m.s_mtp));
        } else {
            if (!*ge) {
                CK(cudaStreamSynchronize(st));
                cudaGraph_t g = nullptr;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                mtp_step_graph_body(h_in, h_out, reuse_row);
                CK(cudaStreamEndCapture(st, &g));
                CK(cudaGraphInstantiate(ge, g, 0));
                CK(cudaGraphDestroy(g));
            }
            CK(cudaGraphLaunch(*ge, st));
        }
    } else {
        mtp_step_graph_body(h_in, h_out, reuse_row);
    }
    if (m.device != 0) {
        if (!m.remote_proxy) return mtp_score_head(h_out);
        DeviceGuard g(m.device);
        CK(cudaMemcpyAsync(m.h_proxy_out, m.r_proxy_out, sizeof(ncx::MtpProxyResult), cudaMemcpyDeviceToHost, m.s_mtp));
        CK(cudaStreamSynchronize(m.s_mtp));
        return *m.h_proxy_out;
    }
    CK(cudaMemcpyAsync(m.h_proxy_out, m.d_proxy_out, sizeof(ncx::MtpProxyResult), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    return *m.h_proxy_out;
}

// Native Pass-2: all four continuation slots read the same Pass-1 output and first draft token.
// They do not append speculative KV cells; accepted real tokens are still caught up by mtp_kv_only.
int Engine::mtp_lora_slots(int d0, int max_slots, std::vector<int>& ch, std::vector<float>& probs) {
    Mtp& m = mtp;
    max_slots = std::max(0, std::min(4, max_slots));
    if (!m.lora_enabled || max_slots == 0) return 0;
    mtp_prepare_embedding(&d0, 1);
    {
        DeviceGuard g(m.device);
        ncx::launch_mtp_lora_slots(m.out, m.h_prev, m.sc.emb, m.d_slot_pos, m.d_lora_A, m.d_lora_B,
                                   m.d_lora_z, m.d_lora_h, H, m.lora_mode, m.lora_scale, m.s_mtp);
        for (int s = 0; s < max_slots; ++s) {
            bf16* hs = m.d_lora_h + (size_t)s * H;
            nc_rmsnorm_bf16(hs, m.norm_out, hs, 1, H, EPS, m.s_mtp);
        }
    }
    int made = 0;
    for (int s = 0; s < max_slots; ++s) {
        const ncx::MtpProxyResult pr = mtp_score_head(m.d_lora_h + (size_t)s * H);
        if (!(pr.prob > 1e-6f)) break;
        ch.push_back(pr.tok);
        probs.push_back(pr.prob);
        ++made;
        if (pr.tok == 2) break;
    }
    return made;
}

// MTP block on N (token, trunk-hidden) pairs: out = m.out [N, 3072] (batched / fallback path)
void Engine::mtp_forward(const int* tok, const bf16* hidden, int N, const bf16* slot_off, bool commit) {
    Mtp& m = mtp;
    mtp_prepare_embedding(tok, N);  // d_emb [N, H], shipped to MTP scratch for a remote block
    hidden = mtp_local_hidden(hidden, (size_t)N);
    MtpComputeScope compute_scope(*this);
    Layer& l = m.l;
    Dsa& d = l.dsa;
    const int64_t NH = (int64_t)N * H;
    auto dbg = [&](const char* what) {
        if (!std::getenv("NCX_MTP_DEBUG")) return;
        cudaError_t de = cudaDeviceSynchronize();
        std::fprintf(stderr, "[mtp-debug] forward N=%d %s: %s\n", N, what, cudaGetErrorString(de));
        if (de != cudaSuccess) std::exit(2);
    };
    nc_rmsnorm_bf16(d_emb, m.norm_e, m.pe, N, H, EPS, st);
    nc_rmsnorm_bf16(hidden, m.norm_h, m.ph, N, H, EPS, st);
    dbg("norm_e/norm_h");
    if (std::getenv("NCX_MTP_DEBUG")) {
        int cur = -1; cudaGetDevice(&cur);
        cudaPointerAttributes aq{}, as{}, ax{}, ay{};
        cudaPointerGetAttributes(&aq, m.lin_e.q); cudaPointerGetAttributes(&as, m.lin_e.sc);
        cudaPointerGetAttributes(&ax, m.pe); cudaPointerGetAttributes(&ay, m.u0_e);
        std::fprintf(stderr, "[mtp-debug] lin_e cur=%d N=%d K=%d q=%d sc=%d x=%d y=%d st=%p\n", cur, m.lin_e.N, m.lin_e.K, aq.device, as.device, ax.device, ay.device, (void*)st);
    }
    qlin(m.lin_e, m.pe, N, m.u0_e);
    dbg("lin_e");
    qlin(m.lin_h, m.ph, N, m.u0);
    dbg("lin_h");
    nc_add_bf16(m.u0, m.u0_e, m.u0, NH, st);
    if (slot_off) nc_add_bf16(m.u0, slot_off, m.u0, NH, st);
    nc_rmsnorm_bf16(m.u0, l.attn_norm, d_normed, N, H, EPS, st);
    dbg("attn_norm");
    // Indexer-free bounded INT8 NoPE dense 16:1 MQA ring
    qlin(d.wq, d_normed, N, d_dsa_q);
    dbg("wq");
    bf16_linear(d_normed, d.wk, d_dsa_k, N, ATT_HD, H);
    bf16_linear(d_normed, d.wv, d_dsa_v, N, ATT_HD, H);
    dbg("wk/wv");
    ncx::launch_mtp_kv_ring_append(d_dsa_k, d_dsa_v, m.kc_i8, m.vc_i8, m.ks_f32, m.vs_f32, nullptr, m.mpos, N, m.W_mtp, st);
    const int kv_len = std::max(1, std::min(m.W_mtp, (m.mpos + N) - m.mpos_lo));
    const int n_splits = (kv_len <= 128) ? 1 : std::min(32, (kv_len + 63) / 64);
    ncx::launch_mtp_mqa_ring(d_dsa_q, m.kc_i8, m.vc_i8, m.ks_f32, m.vs_f32, nullptr, m.mpos, m.mpos_lo, N, m.W_mtp,
                             n_splits, d_split_o, d_split_ml, d_dsa_o, st);
    dbg("kv_ring+mqa");
    qlin(d.wo, d_dsa_o, N, d_mixer);
    dbg("wo");
    m.ring_max_written = std::max(m.ring_max_written, m.mpos + N);
    m.mpos_lo = std::max(m.mpos_lo, (m.mpos + N) - m.W_mtp);

    nc_rmsnorm_bf16(m.u0, l.sc_norm, d_shortcut, N, H, EPS, st);
    nc_add_bf16(m.u0, d_mixer, m.u1, NH, st);
    nc_rmsnorm_bf16(m.u1, l.ffn_norm, d_ffn_in, N, H, EPS, st);
    // shortcut MoE: routed experts read x_sc (resident-masked top-k), shared expert reads x_ffn
    bf16_linear(d_shortcut, l.gate, d_router, N, NEXP, H);
    ncx::launch_mtp_router_topk(d_router, l.router_bias, m.d_res_mask, d_topk_ids, d_topk_wts, N, NEXP, m.topk, ROUTED_SCALE, m.router_mode, st);
    dbg("gate/router");
    bf16_linear(d_shortcut, l.down, d_latent, N, LAT, H);
    dbg("down");
    ncx::launch_routed_experts(m.d_exp, d_topk_ids, d_topk_wts, d_latent, N, m.topk, CLAMP, d_e8p, xs, d_zroute, st);
    dbg("routed_experts");
    nc_rmsnorm_bf16(d_zroute, ones768, d_znorm, N, LAT, EPS, st);
    bf16_linear(d_znorm, l.up, d_routed_out, N, H, LAT);
    dbg("up");
    qlin(l.sh_w1, d_ffn_in, N, d_shared_inter);
    dbg("shared_w1");
    qlin_act(l.sh_w2, d_shared_inter, N, d_shared_out);
    dbg("shared_w2");
    ncx::launch_mtp_res3_rmsnorm(m.u1, d_shared_out, d_routed_out, m.norm_out, m.out, N, H, EPS, st);
    dbg("final");
    if (commit) m.mpos += N;
}

void Engine::argmax_rows(int n, int* out) {
    for (int i = 0; i < n; ++i) nc_argmax_f32(d_logits + (size_t)i * VOCAB, VOCAB, d_amax_id + i, d_amax_val + i, st);
    int32_t r[8] = {};
    CK(cudaMemcpyAsync(r, d_amax_id, (size_t)n * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    for (int i = 0; i < n; ++i) out[i] = (int)r[i];
}

// greedy generation; use_spec=false is the plain T=1 path (same entry point so the two can be compared)
int Engine::spec_generate(const std::vector<int>& prompt, int max_new, std::vector<int>& out, bool use_spec) {
    Mtp& m = mtp;
    const int EOS = 2;
    reset();
    m.reset_ring(0);
    out.clear();
    const int Pn = (int)prompt.size();
    bool have_prev = false;
    for (int o = 0; o < Pn; o += Tmax) {
        const int T = std::min(Tmax, Pn - o);
        forward(prompt.data() + o, T);
        if (use_spec) {
            const int first_cell = std::max(0, (Pn - 1) - m.W_mtp);
            const int c_beg = have_prev ? (o - 1) : o;
            const int c_end = o + T - 1;
            const int run_beg = std::max(c_beg, first_cell);
            const int run_end = std::min(c_end, Pn - 1);
            if (run_beg < run_end) {
                if (m.mpos < run_beg) { m.mpos = run_beg; m.mpos_lo = std::max(m.mpos_lo, run_beg); }
                if (have_prev && run_beg == o - 1) {
                    int t0 = prompt[(size_t)o];
                    mtp_forward(&t0, m.h_prev, 1, nullptr, true);
                    if (run_end > o) {
                        for (int off = 0; off < run_end - o; off += m.scratch_rows) {
                            const int n = std::min(m.scratch_rows, (run_end - o) - off);
                            mtp_forward(prompt.data() + o + 1 + off, d_final_h + (size_t)off * H, n, nullptr, true);
                        }
                    }
                } else {
                    for (int off = 0; off < run_end - run_beg; off += m.scratch_rows) {
                        const int n = std::min(m.scratch_rows, (run_end - run_beg) - off);
                        mtp_forward(prompt.data() + run_beg + 1 + off, d_final_h + (size_t)(run_beg - o + off) * H, n, nullptr, true);
                    }
                }
            } else if (c_end > m.mpos) {
                m.mpos = c_end;
                m.mpos_lo = std::max(m.mpos_lo, c_end);
            }
            if (o + T - 1 >= first_cell - 1 || o + T == Pn) {
                mtp_set_hprev(d_final_h + (size_t)(T - 1) * H);
                have_prev = true;
            }
        }
        if (o + T == Pn) logits(T - 1, 1);
    }
    if (use_spec) mtp_begin_request(prompt.data(), Pn);
    int y_cur = argmax_row0();
    out.push_back(y_cur);
    if (!use_spec) {
        while ((int)out.size() < max_new && y_cur != EOS) {
            forward(&y_cur, 1);
            logits(0, 1);
            y_cur = argmax_row0();
            out.push_back(y_cur);
        }
        return (int)out.size();
    }
    mtp_note_tokens(&y_cur, 1);
    while ((int)out.size() < max_new && y_cur != EOS) {
        ++m.cycles;
        const double tc0 = now_s();
        // ---- Chained Fast Partial-MTP depth 1..7 via CUDA Graph + 2-bit proxy head ----
        const int max_d = std::max(1, std::min({m.depth_limit(acfg.mtp_max_depth), 7, max_new - (int)out.size()}));
        const int p0 = m.mpos;
        ncx::MtpProxyResult pr = mtp_draft_step(&y_cur, p0, 0);
        m.mpos = p0 + 1;
        std::vector<int> chain{pr.tok};
        for (int d = 1; d < max_d; ++d) {
            if (pr.tok == EOS || pr.prob < m.dcut) break;
            const int prev_tok = chain.back();
            pr = mtp_draft_step(&prev_tok, p0 + d, d + 1);
            chain.push_back(pr.tok);
        }
        const int K = (int)chain.size();
        m.drafted += (uint64_t)K;
        const double tcv = now_s(); m.t_draft += tcv - tc0;
        // ---- batched verification: trunk over [y_cur, chain...] with GDP history ----
        std::vector<int> vt((size_t)K + 1);
        vt[0] = y_cur;
        for (int i = 0; i < K; ++i) vt[(size_t)i + 1] = chain[(size_t)i];
        const int pos0 = pos;
        record_hist = true;
        forward(vt.data(), K + 1);
        record_hist = false;
        mtp_prefetch_verify_hidden(K + 1);
        logits(0, K + 1);
        int am[8];
        argmax_rows(K + 1, am);
        const bf16* verify_hidden = mtp_stage_verify_hidden(K + 1);
        int n_acc = 0;
        while (n_acc < K && am[n_acc] == chain[(size_t)n_acc]) ++n_acc;
        // emit accepted drafts and the bonus target token
        bool stop = false;
        for (int j = 0; j < n_acc && !stop; ++j) {
            if ((int)out.size() >= max_new) { stop = true; break; }
            out.push_back(chain[(size_t)j]);
            if (chain[(size_t)j] == EOS) stop = true;
        }
        const int bonus = am[n_acc];
        if (!stop && (int)out.size() < max_new) out.push_back(bonus);
        if (n_acc > 0) mtp_note_tokens(chain.data(), n_acc);
        mtp_note_tokens(&bonus, 1);
        m.accepted += (uint64_t)n_acc;
        m.emitted += (uint64_t)n_acc + 1;
        m.note_depth(K, n_acc, acfg.mtp_max_depth);
        const double tcp = now_s(); m.t_verify += tcp - tcv;
        // commit the accepted GDP state (y_cur + n_acc drafts) in ONE single 2D-grid launch across all GDP layers
        ncx::launch_gdp_commit(m.d_gdp_commit, m.n_gdp_commit, n_acc + 1, GDP_HEADS, -1e30f, st);
        pos = pos0 + n_acc + 1;
        // MTP cache sync: pairs (chain[j], h after token j) for the accepted drafts
        if (n_acc > 0 && !stop && (int)out.size() < max_new) mtp_forward(chain.data(), verify_hidden, n_acc, nullptr, true);
        mtp_set_hprev(verify_hidden + (size_t)n_acc * H);
        y_cur = bonus;
        m.t_post += now_s() - tcp;
        if (stop) break;
    }
    return (int)out.size();
}
