// ═════════════════════════════════════════════════════════════════════════════
//  ctcgn.cc  –  Confidence-Gated Temporal GCN Prefetcher (CTCGN)
//
//  Architecture:
//    [TRACED core]  →  GCN  →  GRU  →  Softmax(top-5 deltas)
//                                              │
//                                   [CGCP post-processing layer]
//                                     C = P₁ − P₂
//                                     if C < θᵢ          → suppress
//                                     if θᵢ ≤ C ≤ θ_high → issue 1 prefetch
//                                     if C > θ_high       → issue 2 prefetches
//                                     θᵢ ← α·θᵢ + (1−α)·(1 − acc_ewma_i)
//
//  No GCN/GRU weight changes; CGCP is a pure post-processing filter.
// ═════════════════════════════════════════════════════════════════════════════

// FIX: was "ctcgn.h" (lowercase) while the file was named Ctcgn.h (capital C).
//      Renamed header to ctcgn.h for consistency on case-sensitive filesystems.
#include "Ctcgn.h"
#include "cache.h"

#include <cassert>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <fstream>

// ─────────────────────────────────────────────────────────────────────────────
//  Math helpers
// ─────────────────────────────────────────────────────────────────────────────
static inline float ctcgn_sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
static inline float ctcgn_relu(float x)    { return x > 0.f ? x : 0.f; }

// matrix-vector multiply  y[i] += Σ_j M[i][j] * x[j]
static void ctcgn_matvec(const CtcgnMatrix& M, const float* x, float* y)
{
    for (int i = 0; i < M.rows; ++i)
        for (int j = 0; j < M.cols; ++j)
            y[i] += M.at(i,j) * x[j];
}

// sparse Â × dense B  →  C[k][d] = Σ_j A[k][j] * B[j][d]
static CtcgnMatrix ctcgn_sparse_mm(const std::vector<std::vector<float>>& A,
                                    const CtcgnMatrix& B)
{
    int K = static_cast<int>(A.size());
    CtcgnMatrix C(K, B.cols, 0.f);
    for (int k = 0; k < K; ++k)
        for (int j = 0; j < K; ++j) {
            if (A[k][j] == 0.f) continue;
            for (int d = 0; d < B.cols; ++d)
                C.at(k,d) += A[k][j] * B.at(j,d);
        }
    return C;
}

// dense A × dense B  →  C[i][d] = Σ_j A[i][j] * B[j][d]
static CtcgnMatrix ctcgn_dense_mm(const CtcgnMatrix& A, const CtcgnMatrix& B)
{
    assert(A.cols == B.rows);
    CtcgnMatrix C(A.rows, B.cols, 0.f);
    for (int i = 0; i < A.rows; ++i)
        for (int j = 0; j < A.cols; ++j) {
            if (A.at(i,j) == 0.f) continue;
            for (int d = 0; d < B.cols; ++d)
                C.at(i,d) += A.at(i,j) * B.at(j,d);
        }
    return C;
}

// ─────────────────────────────────────────────────────────────────────────────
//  Normalise adjacency  Â = D^{−1/2} A D^{−1/2}
// ─────────────────────────────────────────────────────────────────────────────
void CtcgnPrefetcher::renorm_adj()
{
    int K = CTCGN_K;
    std::vector<float> deg(K, 0.f);
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j)
            deg[i] += adj[i][j];

    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j) {
            if (adj[i][j] == 0.f) { adj_norm[i][j] = 0.f; continue; }
            float di = deg[i] > 0.f ? 1.f / std::sqrt(deg[i]) : 0.f;
            float dj = deg[j] > 0.f ? 1.f / std::sqrt(deg[j]) : 0.f;
            adj_norm[i][j] = adj[i][j] * di * dj;
        }
}

// ─────────────────────────────────────────────────────────────────────────────
//  Similarity (Equation 4):  1 if same page, else exp(−|Δdelta+Δoffset+ΔPC|)
// ─────────────────────────────────────────────────────────────────────────────
float CtcgnPrefetcher::similarity(const CtcgnAccessFeature& a,
                                   const CtcgnAccessFeature& b) const
{
    if (a.raw_page == b.raw_page) return 1.f;
    float diff = std::abs(a.delta  - b.delta)
               + std::abs(a.offset - b.offset)
               + std::abs(a.pc     - b.pc);
    return std::exp(-diff);
}

// ─────────────────────────────────────────────────────────────────────────────
//  Algorithm 1 – find best cluster for feature f
// ─────────────────────────────────────────────────────────────────────────────
int CtcgnPrefetcher::find_cluster(const CtcgnAccessFeature& f)
{
    float best_sim    = -1.f;
    int   best_idx    = -1;
    int   first_empty = -1;

    for (int j = 0; j < CTCGN_K; ++j) {
        if (clusters[j].empty()) {
            if (first_empty < 0) first_empty = j;
            continue;
        }
        float s = similarity(f, clusters[j].tail());
        if (s > best_sim) { best_sim = s; best_idx = j; }
    }

    if (best_idx < 0)
        best_idx = (first_empty >= 0) ? first_empty : 0;
    return best_idx;
}

// ─────────────────────────────────────────────────────────────────────────────
//  Algorithm 1 – combination & alignment
// ─────────────────────────────────────────────────────────────────────────────
void CtcgnPrefetcher::combine_and_align()
{
    // Merge small clusters that share the same last raw_delta
    for (int i = 0; i < CTCGN_K; ++i) {
        if (clusters[i].empty() || clusters[i].size() >= CTCGN_COMBINE_THRESH)
            continue;
        for (int j = i + 1; j < CTCGN_K; ++j) {
            if (clusters[j].empty()) continue;
            if (clusters[i].tail().raw_delta != clusters[j].tail().raw_delta)
                continue;

            if (clusters[i].size() < clusters[j].size()) {
                // j is larger → j absorbs i; i becomes empty
                clusters[j].extend(clusters[i]);
                clusters[i].entries.clear();
                // FIX: do NOT overwrite j's label_table/theta/acc_ewma.
                //      j is the survivor and already has the right state.
                //      i is empty and will be re-initialised on next use.
            } else {
                // i is larger (or equal) → i absorbs j; j becomes empty
                clusters[i].extend(clusters[j]);
                clusters[j].entries.clear();
                // FIX: do NOT overwrite i's label_table/theta/acc_ewma with j's.
                //      i is the survivor and must keep its own accumulated state.
                //      Original code wrongly did: label_tables[i] = label_tables[j]
                //      which destroyed i's history with the loser cluster's data.
            }
            break;
        }
    }

    // Alignment: pad short clusters by repeating their tail
    int max_len = 0;
    for (int i = 0; i < CTCGN_K; ++i)
        max_len = std::max(max_len, clusters[i].size());
    if (max_len == 0) return;
    max_len = std::min(max_len, CTCGN_SEQ_LEN);

    for (int i = 0; i < CTCGN_K; ++i) {
        if (clusters[i].empty()) continue;
        while (clusters[i].size() < max_len)
            clusters[i].entries.push_back(clusters[i].tail());
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  Build feature matrix  X ∈ ℝ^{K × FEAT_DIM}  (tail of each cluster)
// ─────────────────────────────────────────────────────────────────────────────
void CtcgnPrefetcher::build_feat_mat()
{
    feat_mat.zero();
    for (int k = 0; k < CTCGN_K; ++k) {
        if (clusters[k].empty()) continue;
        const auto& f = clusters[k].tail();
        feat_mat.at(k, 0) = f.pc;
        feat_mat.at(k, 1) = f.delta;
        feat_mat.at(k, 2) = f.page;
        feat_mat.at(k, 3) = f.offset;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  GCN forward (Equation 5):
//      H = σ( Â · ReLU( Â · X · W₀ ) · W₁ )
//  Returns H ∈ ℝ^{K × HIDDEN_DIM}
// ─────────────────────────────────────────────────────────────────────────────
CtcgnMatrix CtcgnPrefetcher::gcn_forward(const CtcgnMatrix& X)
{
    // Step 1 – Â · X   → [K × FEAT_DIM]
    CtcgnMatrix AX  = ctcgn_sparse_mm(adj_norm, X);
    // Step 2 – AX · W₀ → [K × HIDDEN_DIM]  then ReLU
    CtcgnMatrix H0  = ctcgn_dense_mm(AX, gcn_weights.W0);
    for (auto& v : H0.data) v = ctcgn_relu(v);
    // Step 3 – Â · H₀  → [K × HIDDEN_DIM]
    CtcgnMatrix AH0 = ctcgn_sparse_mm(adj_norm, H0);
    // Step 4 – AH0 · W₁ → [K × HIDDEN_DIM]  then σ
    CtcgnMatrix H1  = ctcgn_dense_mm(AH0, gcn_weights.W1);
    for (auto& v : H1.data) v = ctcgn_sigmoid(v);
    return H1;
}

// ─────────────────────────────────────────────────────────────────────────────
//  GRU step for cluster k  (Equation 6)
//  x_k : GCN output for cluster k  [HIDDEN_DIM]
// ─────────────────────────────────────────────────────────────────────────────
void CtcgnPrefetcher::gru_step(int k, const std::vector<float>& x_k)
{
    auto& h = gru_hidden[k];
    auto& W = gru_weights;

    std::vector<float> u(CTCGN_HIDDEN_DIM, 0.f);
    std::vector<float> r(CTCGN_HIDDEN_DIM, 0.f);
    std::vector<float> c(CTCGN_HIDDEN_DIM, 0.f);
    std::vector<float> h_new(CTCGN_HIDDEN_DIM, 0.f);

    // u_t = σ( W_u x_t + U_u h_{t−1} + b_u )
    // r_t = σ( W_r x_t + U_r h_{t−1} + b_r )
    for (int i = 0; i < CTCGN_HIDDEN_DIM; ++i) {
        float su = W.bu[i], sr = W.br[i];
        for (int j = 0; j < CTCGN_HIDDEN_DIM; ++j) {
            su += W.Wu.at(i,j) * x_k[j] + W.Uu.at(i,j) * h[j];
            sr += W.Wr.at(i,j) * x_k[j] + W.Ur.at(i,j) * h[j];
        }
        u[i] = ctcgn_sigmoid(su);
        r[i] = ctcgn_sigmoid(sr);
    }

    // c_t = tanh( W_c x_t + U_c (r_t ⊙ h_{t−1}) + b_c )
    for (int i = 0; i < CTCGN_HIDDEN_DIM; ++i) {
        float sc = W.bc[i];
        for (int j = 0; j < CTCGN_HIDDEN_DIM; ++j)
            sc += W.Wc.at(i,j) * x_k[j] + W.Uc.at(i,j) * (r[j] * h[j]);
        c[i] = std::tanh(sc);
    }

    // h_t = u_t ⊙ h_{t−1} + (1 − u_t) ⊙ c_t
    for (int i = 0; i < CTCGN_HIDDEN_DIM; ++i)
        h_new[i] = u[i] * h[i] + (1.f - u[i]) * c[i];

    gru_hidden[k] = h_new;
}

// ─────────────────────────────────────────────────────────────────────────────
//  CGCP confidence prediction  (Equation 7 + confidence margin)
//
//  Computes full softmax over NUM_LABELS logits, then returns:
//    top1_idx, top2_idx  – indices of P₁ and P₂
//    confidence C = P₁ − P₂
//    delta1, delta2      – raw deltas for top-1 and top-2
// ─────────────────────────────────────────────────────────────────────────────
CtcgnPredResult CtcgnPrefetcher::softmax_predict_cgcp(int k) const
{
    const auto& h = gru_hidden[k];
    const auto& W = gru_weights;

    // Compute logits  y = W_o · h_k + b_o
    std::vector<float> logits(CTCGN_NUM_LABELS, 0.f);
    for (int j = 0; j < CTCGN_NUM_LABELS; ++j) {
        logits[j] = W.bo[j];
        for (int i = 0; i < CTCGN_HIDDEN_DIM; ++i)
            logits[j] += W.Wo.at(i,j) * h[i];
    }

    // Numerically-stable softmax
    float maxl   = *std::max_element(logits.begin(), logits.end());
    float sumexp = 0.f;
    for (auto& v : logits) { v = std::exp(v - maxl); sumexp += v; }
    if (sumexp > 0.f)
        for (auto& v : logits) v /= sumexp;

    // Find top-1 and top-2 probabilities
    int   top1 = 0, top2 = -1;
    float p1   = logits[0], p2 = -1.f;

    for (int j = 1; j < CTCGN_NUM_LABELS; ++j) {
        if (logits[j] > p1) {
            p2   = p1;  top2 = top1;
            p1   = logits[j]; top1 = j;
        } else if (logits[j] > p2 || top2 < 0) {
            p2   = logits[j]; top2 = j;
        }
    }

    // Confidence  C = P₁ − P₂  (∈ [0, 1])
    float confidence = (top2 >= 0) ? std::max(0.f, p1 - p2) : p1;

    CtcgnPredResult res;
    res.top1_idx   = top1;
    res.top2_idx   = (top2 >= 0) ? top2 : 0;
    res.confidence = confidence;
    res.delta1     = label_tables[k].get(top1);
    res.delta2     = label_tables[k].get(res.top2_idx);
    return res;
}

// ─────────────────────────────────────────────────────────────────────────────
//  CGCP accuracy & threshold update
//
//  Called each time cluster k receives a new real demand access.
//  observed_delta  – actual stride from previous access to current access.
//
//  Update equations:
//    was_correct   = (observed_delta == last_pred_delta[k])
//    acc_ewma_i   ← (1 − α_acc) · acc_ewma_i + α_acc · was_correct
//    θᵢ           ← α_θ · θᵢ + (1 − α_θ) · (1 − acc_ewma_i)
//
//  Intuition: when accuracy is high, (1 − acc) is small → θ shrinks →
//  we issue more prefetches.  When accuracy falls, θ rises → we suppress
//  low-confidence predictions to avoid cache pollution.
// ─────────────────────────────────────────────────────────────────────────────
void CtcgnPrefetcher::update_cgcp_state(int k, int64_t observed_delta)
{
    if (!cluster_has_pending_pred[k]) return;

    // ── 1. Check whether the previous prediction was correct ─────────────────
    bool was_correct = (observed_delta == cluster_last_pred_delta[k]);
    if (was_correct) ++stat_pred_correct;
    else             ++stat_pred_wrong;

    // ── 2. EWMA accuracy update ───────────────────────────────────────────────
    float correct_val = was_correct ? 1.f : 0.f;
    cluster_acc_ewma[k] = (1.f - CTCGN_ALPHA_ACC) * cluster_acc_ewma[k]
                         + CTCGN_ALPHA_ACC * correct_val;

    // ── 3. Adaptive threshold update  θᵢ ← α·θᵢ + (1−α)·(1−acc) ────────────
    float target_theta  = 1.f - cluster_acc_ewma[k];
    cluster_theta[k]    = CTCGN_ALPHA_THETA * cluster_theta[k]
                        + (1.f - CTCGN_ALPHA_THETA) * target_theta;

    // Clamp θ to a reasonable range so it never fully opens or fully blocks
    cluster_theta[k] = std::max(0.05f, std::min(0.95f, cluster_theta[k]));

    cluster_has_pending_pred[k] = false;
}

// ─────────────────────────────────────────────────────────────────────────────
//  TRACED-compatible wrappers (keep the old API usable internally)
// ─────────────────────────────────────────────────────────────────────────────
int CtcgnPrefetcher::softmax_predict(int k)
{
    return softmax_predict_cgcp(k).top1_idx;
}

int64_t CtcgnPrefetcher::predict_delta(int k)
{
    return label_tables[k].get(softmax_predict(k));
}

// ─────────────────────────────────────────────────────────────────────────────
//  Output-layer training  (cross-entropy gradient on W_o, b_o only)
// ─────────────────────────────────────────────────────────────────────────────
void CtcgnPrefetcher::train_output(int k, int true_label_idx)
{
    if (true_label_idx < 0 || true_label_idx >= CTCGN_NUM_LABELS) return;

    auto& h = gru_hidden[k];
    auto& W = gru_weights;

    // Recompute softmax probabilities
    std::vector<float> logits(CTCGN_NUM_LABELS, 0.f);
    for (int j = 0; j < CTCGN_NUM_LABELS; ++j) {
        logits[j] = W.bo[j];
        for (int i = 0; i < CTCGN_HIDDEN_DIM; ++i)
            logits[j] += W.Wo.at(i,j) * h[i];
    }
    float maxl = *std::max_element(logits.begin(), logits.end());
    float sumexp = 0.f;
    for (auto& v : logits) { v = std::exp(v - maxl); sumexp += v; }
    for (auto& v : logits) v /= sumexp;

    // dL/d logit_j = p_j − 1{j == true}
    std::vector<float> dlogit(CTCGN_NUM_LABELS);
    for (int j = 0; j < CTCGN_NUM_LABELS; ++j)
        dlogit[j] = logits[j] - (j == true_label_idx ? 1.f : 0.f);

    // SGD step on W_o and b_o
    for (int i = 0; i < CTCGN_HIDDEN_DIM; ++i)
        for (int j = 0; j < CTCGN_NUM_LABELS; ++j)
            W.Wo.at(i,j) -= CTCGN_LR * dlogit[j] * h[i];
    for (int j = 0; j < CTCGN_NUM_LABELS; ++j)
        W.bo[j] -= CTCGN_LR * dlogit[j];
}

// ─────────────────────────────────────────────────────────────────────────────
//  Main entry point: process one memory access
// ─────────────────────────────────────────────────────────────────────────────
void CtcgnPrefetcher::access(uint64_t pc, uint64_t addr)
{
    ++stat_total_accesses;

    // ── 1. Build AccessFeature ────────────────────────────────────────────────
    uint64_t page   = addr / CTCGN_PAGE_SIZE;
    uint64_t offset = (addr % CTCGN_PAGE_SIZE) / CTCGN_BLOCK_SIZE;

    CtcgnAccessFeature f;
    f.raw_pc     = pc;
    f.raw_page   = page;
    f.raw_offset = offset;

    // PC normalisation via XOR-fold hash (Eq. 3)
    uint64_t hpc = pc;
    for (int shift = CTCGN_HASH_BITS; shift < 64; shift += CTCGN_HASH_BITS)
        hpc ^= (pc >> shift);
    hpc   &= (1ull << CTCGN_HASH_BITS) - 1ull;
    f.pc   = static_cast<float>(hpc) / static_cast<float>(1ull << CTCGN_HASH_BITS);
    f.page = static_cast<float>(page   & 0xFFFFu) / 65535.f;
    f.offset = static_cast<float>(offset & 0x3Fu)  / 63.f;

    // ── 2. Clustering ─────────────────────────────────────────────────────────
    int cluster_idx = find_cluster(f);

    // Compute delta relative to the previous tail of the assigned cluster
    int64_t observed_delta = 0;
    if (!clusters[cluster_idx].empty()) {
        int64_t prev_addr = static_cast<int64_t>(
            clusters[cluster_idx].tail().raw_page   * CTCGN_PAGE_SIZE  +
            clusters[cluster_idx].tail().raw_offset * CTCGN_BLOCK_SIZE);
        int64_t cur_addr  = static_cast<int64_t>(
            page   * CTCGN_PAGE_SIZE  +
            offset * CTCGN_BLOCK_SIZE);
        observed_delta  = (cur_addr - prev_addr)
                         / static_cast<int64_t>(CTCGN_BLOCK_SIZE);
        f.raw_delta     = observed_delta;
    } else {
        f.raw_delta = 0;
    }

    // Normalise delta
    constexpr float DELTA_SCALE = 32768.f;
    float clamped = static_cast<float>(
        std::max(std::min(f.raw_delta, (int64_t)32767), (int64_t)-32768));
    f.delta = clamped / DELTA_SCALE;

    // Record label
    if (f.raw_delta != 0)
        label_tables[cluster_idx].record(f.raw_delta);

    // ── 3. CGCP accuracy update for this cluster ──────────────────────────────
    //  We verify the prediction we issued on the *previous* access to this
    //  cluster using the newly observed delta.
    if (f.raw_delta != 0)
        update_cgcp_state(cluster_idx, f.raw_delta);

    // ── 4. Update adjacency graph ─────────────────────────────────────────────
    if (last_cluster_idx >= 0 && last_cluster_idx != cluster_idx) {
        adj[last_cluster_idx][cluster_idx] = 1.f;
        adj[cluster_idx][last_cluster_idx] = 1.f;
    }

    clusters[cluster_idx].append(f);
    last_cluster_idx = cluster_idx;
    ++access_count;

    // ── 5. Periodic maintenance ───────────────────────────────────────────────
    if (access_count % 512 == 0) {
        combine_and_align();
        renorm_adj();
    }

    // ── 6. GCN + GRU forward pass ─────────────────────────────────────────────
    build_feat_mat();
    CtcgnMatrix H = gcn_forward(feat_mat);

    for (int k = 0; k < CTCGN_K; ++k) {
        std::vector<float> h_k(CTCGN_HIDDEN_DIM);
        for (int d = 0; d < CTCGN_HIDDEN_DIM; ++d)
            h_k[d] = H.at(k, d);
        gru_step(k, h_k);
    }

    // ── 7. Online training ────────────────────────────────────────────────────
    if (f.raw_delta != 0) {
        int true_idx = -1;
        for (int i = 0; i < label_tables[cluster_idx].count; ++i) {
            if (label_tables[cluster_idx].get(i) == f.raw_delta) {
                true_idx = i; break;
            }
        }
        if (true_idx >= 0)
            train_output(cluster_idx, true_idx);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  Convenience: cache-line-aligned prefetch address from a raw delta
// ─────────────────────────────────────────────────────────────────────────────
static inline uint64_t make_pf_addr(uint64_t base, int64_t delta)
{
    if (delta == 0) return 0;
    int64_t pf = static_cast<int64_t>(base)
               + delta * static_cast<int64_t>(CTCGN_BLOCK_SIZE);
    if (pf <= 0) return 0;
    return static_cast<uint64_t>(pf);
}

// ═════════════════════════════════════════════════════════════════════════════
//  ChampSim interface
// ═════════════════════════════════════════════════════════════════════════════

void Ctcgn::prefetcher_initialize()
{
    // Nothing extra to set up; CtcgnPrefetcher constructor handles it.
}

uint32_t Ctcgn::prefetcher_cache_operate(
    champsim::address addr,
    champsim::address ip,
    uint8_t           /*cache_hit*/,
    bool              /*useful_prefetch*/,
    access_type       /*type*/,
    uint32_t          metadata_in)
{
    const uint64_t raw_addr = addr.to<uint64_t>();
    const uint64_t raw_ip   = ip.to<uint64_t>();

    // ── Run TRACED core (clustering + GCN + GRU + online training) ───────────
    state.access(raw_ip, raw_addr);

    int k = state.last_cluster_idx;
    if (k < 0) return metadata_in;

    // ── CGCP post-processing layer ────────────────────────────────────────────
    //  Step 1: compute confidence  C = P₁ − P₂
    CtcgnPredResult pred = state.softmax_predict_cgcp(k);
    float C       = pred.confidence;
    float theta_k = state.cluster_theta[k];

    // ── Gate decision ─────────────────────────────────────────────────────────
    if (C < theta_k) {
        // Low confidence → suppress entirely (avoid cache pollution)
        ++state.stat_prefetch_suppressed;
        state.cluster_has_pending_pred[k] = false;
        return metadata_in;
    }

    // ── Sanity-checked prefetch helper ────────────────────────────────────────
    // FIX: track how many prefetches were actually issued and which delta was
    //      last sent, so accuracy tracking and stats are correct even when
    //      pf1 is blocked by the guard but pf2 is not.
    int     issued_count    = 0;
    int64_t last_issued_delta = 0;

    auto issue_pf = [&](uint64_t pf_raw, int64_t delta) {
        if (pf_raw == 0 || pf_raw == raw_addr) return;
        int64_t diff = static_cast<int64_t>(pf_raw)
                     - static_cast<int64_t>(raw_addr);
        // Sanity guard: don't prefetch more than 256 cache lines ahead
        if (std::abs(diff) >= static_cast<int64_t>(256 * CTCGN_BLOCK_SIZE))
            return;
        champsim::address pf_addr{(pf_raw >> 6) << 6};
        prefetch_line(pf_addr, true, metadata_in);
        ++issued_count;
        last_issued_delta = delta;   // track the delta that was actually issued
    };

    // ── Issue top-1 prefetch ──────────────────────────────────────────────────
    uint64_t pf1 = make_pf_addr(raw_addr, pred.delta1);
    issue_pf(pf1, pred.delta1);

    if (C > CTCGN_THETA_HIGH) {
        // Very high confidence → multi-prefetch: also issue the 2nd-best delta
        uint64_t pf2 = make_pf_addr(raw_addr, pred.delta2);
        issue_pf(pf2, pred.delta2);
    }

    // ── Update stats based on how many prefetches were actually issued ────────
    if (issued_count == 0) {
        // Both candidates were rejected by the sanity guard → treat as suppress
        ++state.stat_prefetch_suppressed;
        state.cluster_has_pending_pred[k] = false;
    } else {
        if (C > CTCGN_THETA_HIGH)
            ++state.stat_prefetch_multi;
        else
            ++state.stat_prefetch_single;

        // Record the delta that was actually sent last so update_cgcp_state
        // can correctly verify it on the next access to this cluster.
        // FIX: was always recording pred.delta1 even when only pf2 was issued.
        state.cluster_last_pred_delta[k]  = last_issued_delta;
        state.cluster_has_pending_pred[k] = true;
    }

    return metadata_in;
}

uint32_t Ctcgn::prefetcher_cache_fill(
    champsim::address /*addr*/,
    long              /*set*/,
    long              /*way*/,
    uint8_t           /*prefetch*/,
    champsim::address /*evicted_addr*/,
    uint32_t          metadata_in)
{
    return metadata_in;
}

void Ctcgn::prefetcher_cycle_operate() {}

void Ctcgn::prefetcher_final_stats()
{
    uint64_t total_issued = state.stat_prefetch_single
                          + state.stat_prefetch_multi;
    uint64_t total_preds  = state.stat_pred_correct + state.stat_pred_wrong;
    double   accuracy     = total_preds > 0
                           ? 100.0 * state.stat_pred_correct / total_preds
                           : 0.0;

    std::cout << "\n──────────────────────────────────────────────────\n"
              << "  CTCGN (Confidence-Gated TCGN) Final Statistics\n"
              << "──────────────────────────────────────────────────\n"
              << "  Total accesses processed : " << state.stat_total_accesses  << "\n"
              << "  Prefetches suppressed    : " << state.stat_prefetch_suppressed
                                                  << "  (C < θᵢ)\n"
              << "  Single prefetches issued : " << state.stat_prefetch_single
                                                  << "  (θᵢ ≤ C ≤ θ_high)\n"
              << "  Multi  prefetches issued : " << state.stat_prefetch_multi
                                                  << "  (C > θ_high = "
                                                  << CTCGN_THETA_HIGH << ")\n"
              << "  Total  prefetches issued : " << total_issued                << "\n"
              << "  Verified predictions     : " << total_preds                 << "\n"
              << "  Prediction accuracy      : " << accuracy                    << " %\n"
              << "  Correct / Wrong          : " << state.stat_pred_correct
                                                  << " / " << state.stat_pred_wrong << "\n";

    // Per-cluster θ snapshot (first 16 clusters)
    std::cout << "\n  Per-cluster θ (first 16 clusters):\n  ";
    for (int i = 0; i < 16 && i < CTCGN_K; ++i)
        std::cout << "[" << i << "]=" << std::fixed
                  << std::setprecision(3) << state.cluster_theta[i] << "  ";
    std::cout << "\n──────────────────────────────────────────────────\n\n";
}