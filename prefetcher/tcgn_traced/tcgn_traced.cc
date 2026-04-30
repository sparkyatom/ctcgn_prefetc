#include "tcgn_traced.h"
#include "cache.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <fstream>

// ─────────────────────────────────────────────────────────────────────────────
//  Math helpers
// ─────────────────────────────────────────────────────────────────────────────
static inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
static inline float relu(float x)    { return x > 0.f ? x : 0.f; }

// matrix-vector multiply:  y[i] += sum_j M[i][j] * x[j]
static void matvec(const Matrix& M, const float* x, float* y)
{
    for (int i = 0; i < M.rows; ++i)
        for (int j = 0; j < M.cols; ++j)
            y[i] += M.at(i,j) * x[j];
}

// sparse-dense multiply:  C[k][d] = sum_j A[k][j] * B[j][d]
static Matrix sparse_mm(const std::vector<std::vector<float>>& A,
                         const Matrix& B)
{
    int K = static_cast<int>(A.size());
    Matrix C(K, B.cols, 0.f);
    for (int k = 0; k < K; ++k)
        for (int j = 0; j < K; ++j) {
            if (A[k][j] == 0.f) continue;
            for (int d = 0; d < B.cols; ++d)
                C.at(k,d) += A[k][j] * B.at(j,d);
        }
    return C;
}

// dense-dense multiply:  C[i][d] = sum_j A[i][j] * B[j][d]
static Matrix dense_mm(const Matrix& A, const Matrix& B)
{
    assert(A.cols == B.rows);
    Matrix C(A.rows, B.cols, 0.f);
    for (int i = 0; i < A.rows; ++i)
        for (int j = 0; j < A.cols; ++j) {
            if (A.at(i,j) == 0.f) continue;
            for (int d = 0; d < B.cols; ++d)
                C.at(i,d) += A.at(i,j) * B.at(j,d);
        }
    return C;
}

// ─────────────────────────────────────────────────────────────────────────────
//  Normalise adjacency:  Â = D^{-1/2} (A + I) D^{-1/2}
// ─────────────────────────────────────────────────────────────────────────────
void TracedPrefetcher::renorm_adj()
{
    int K = TRACED_K;
    // degree vector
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
//  Similarity function (Equation 4 in the paper)
//  Similarity = 1                               if Page1 == Page2
//             = exp(-( |Δ1-Δ2| + |Off1-Off2| + |PC1-PC2| ))   otherwise
// ─────────────────────────────────────────────────────────────────────────────
float TracedPrefetcher::similarity(const AccessFeature& a,
                                    const AccessFeature& b) const
{
    if (a.raw_page == b.raw_page) return 1.f;
    float diff = std::abs(a.delta - b.delta)
               + std::abs(a.offset - b.offset)
               + std::abs(a.pc    - b.pc);
    return std::exp(-diff);
}

// ─────────────────────────────────────────────────────────────────────────────
//  Algorithm 1 – initial clustering step
//  Returns the cluster index the feature was assigned to.
// ─────────────────────────────────────────────────────────────────────────────
int TracedPrefetcher::find_cluster(const AccessFeature& f)
{
    float best_sim   = -1.f;
    int   best_idx   = -1;
    int   first_empty = -1;

    for (int j = 0; j < TRACED_K; ++j) {
        if (clusters[j].empty()) {
            if (first_empty < 0) first_empty = j;
            continue;
        }
        float s = similarity(f, clusters[j].tail());
        if (s > best_sim) {
            best_sim = s;
            best_idx = j;
        }
    }

    if (best_idx < 0) {
        // all clusters empty – use first slot
        best_idx = (first_empty >= 0) ? first_empty : 0;
    }
    return best_idx;
}

// ─────────────────────────────────────────────────────────────────────────────
//  Algorithm 1 – combination & alignment
// ─────────────────────────────────────────────────────────────────────────────
void TracedPrefetcher::combine_and_align()
{
    // Combination: merge two clusters with the same last raw_delta
    // (only consider clusters with < TRACED_COMBINE_THRESH entries)
    for (int i = 0; i < TRACED_K; ++i) {
        if (clusters[i].empty()) continue;
        if (clusters[i].size() >= TRACED_COMBINE_THRESH) continue;

        for (int j = i + 1; j < TRACED_K; ++j) {
            if (clusters[j].empty()) continue;
            if (clusters[i].tail().raw_delta != clusters[j].tail().raw_delta)
                continue;

            // merge shorter into longer
            if (clusters[i].size() < clusters[j].size()) {
                clusters[j].extend(clusters[i]);
                clusters[i].entries.clear();
                label_tables[i] = label_tables[j]; // transfer labels
            } else {
                clusters[i].extend(clusters[j]);
                clusters[j].entries.clear();
                // FIX: transfer label_tables from j into i (was missing,
                //      leaving cluster i with stale/empty label data after merge)
                label_tables[i] = label_tables[j];
            }
            break;
        }
    }

    // Find maximum length among non-empty clusters
    int max_len = 0;
    for (int i = 0; i < TRACED_K; ++i)
        max_len = std::max(max_len, clusters[i].size());
    if (max_len == 0) return;
    max_len = std::min(max_len, TRACED_SEQ_LEN);

    // Alignment: pad short clusters by repeating tail
    // FIX: compare int vs int instead of int vs size_t (was static_cast<size_t>)
    for (int i = 0; i < TRACED_K; ++i) {
        if (clusters[i].empty()) continue;
        while (clusters[i].size() < max_len) {
            clusters[i].entries.push_back(clusters[i].tail());
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  Build feature matrix  X ∈ R^{K × FEAT_DIM}
//  Each row = tail feature of that cluster
// ─────────────────────────────────────────────────────────────────────────────
void TracedPrefetcher::build_feat_mat()
{
    feat_mat.zero();
    for (int k = 0; k < TRACED_K; ++k) {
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
//      H = σ( Â · ReLU( Â · X · W0 ) · W1 )
//  Returns H ∈ R^{K × HIDDEN_DIM}
// ─────────────────────────────────────────────────────────────────────────────
Matrix TracedPrefetcher::gcn_forward(const Matrix& X)
{
    // Step 1: A_hat * X  → [K × FEAT_DIM]
    Matrix AX = sparse_mm(adj_norm, X);

    // Step 2: AX * W0    → [K × HIDDEN_DIM]
    Matrix H0 = dense_mm(AX, gcn_weights.W0);

    // Apply ReLU
    for (auto& v : H0.data) v = relu(v);

    // Step 3: A_hat * H0 → [K × HIDDEN_DIM]
    Matrix AH0 = sparse_mm(adj_norm, H0);

    // Step 4: AH0 * W1   → [K × HIDDEN_DIM]
    Matrix H1 = dense_mm(AH0, gcn_weights.W1);

    // Apply sigmoid (σ in the paper)
    for (auto& v : H1.data) v = sigmoid(v);

    return H1;
}

// ─────────────────────────────────────────────────────────────────────────────
//  GRU step for cluster k  (Equation 6)
//  x_k : GCN output for cluster k  [HIDDEN_DIM]
// ─────────────────────────────────────────────────────────────────────────────
void TracedPrefetcher::gru_step(int k, const std::vector<float>& x_k)
{
    auto& h = gru_hidden[k];
    auto& W = gru_weights;

    std::vector<float> u(TRACED_HIDDEN_DIM, 0.f);
    std::vector<float> r(TRACED_HIDDEN_DIM, 0.f);
    std::vector<float> c(TRACED_HIDDEN_DIM, 0.f);
    std::vector<float> h_new(TRACED_HIDDEN_DIM, 0.f);

    // u_t = σ( W_u · x_t  +  U_u · h_{t-1}  +  b_u )
    // r_t = σ( W_r · x_t  +  U_r · h_{t-1}  +  b_r )
    // c_t = tanh( W_c · x_t  +  U_c · (r_t * h_{t-1})  +  b_c )
    // h_t = u_t * h_{t-1}  +  (1 - u_t) * c_t

    // FIX: removed unused variable 'sc' from this loop (was declared as
    //      "float su = ..., sr = ..., sc = W.bc[i]" but sc was never used
    //      here — it was shadowed/re-declared in the second loop below,
    //      causing a dead-variable warning and potential confusion)
    for (int i = 0; i < TRACED_HIDDEN_DIM; ++i) {
        float su = W.bu[i], sr = W.br[i];
        for (int j = 0; j < TRACED_HIDDEN_DIM; ++j) {
            su += W.Wu.at(i,j) * x_k[j]  +  W.Uu.at(i,j) * h[j];
            sr += W.Wr.at(i,j) * x_k[j]  +  W.Ur.at(i,j) * h[j];
        }
        u[i] = sigmoid(su);
        r[i] = sigmoid(sr);
    }
    for (int i = 0; i < TRACED_HIDDEN_DIM; ++i) {
        float sc = W.bc[i];
        for (int j = 0; j < TRACED_HIDDEN_DIM; ++j)
            sc += W.Wc.at(i,j) * x_k[j]  +  W.Uc.at(i,j) * (r[j] * h[j]);
        c[i] = std::tanh(sc);
    }
    for (int i = 0; i < TRACED_HIDDEN_DIM; ++i)
        h_new[i] = u[i] * h[i] + (1.f - u[i]) * c[i];

    gru_hidden[k] = h_new;
}

// ─────────────────────────────────────────────────────────────────────────────
//  Softmax prediction (Equation 7)
//  y = W_o · h_k  + b_o
//  Returns the index of the class with highest probability.
// ─────────────────────────────────────────────────────────────────────────────
int TracedPrefetcher::softmax_predict(int k)
{
    auto& h = gru_hidden[k];
    auto& W = gru_weights;

    std::vector<float> logits(TRACED_NUM_LABELS, 0.f);
    for (int j = 0; j < TRACED_NUM_LABELS; ++j) {
        logits[j] = W.bo[j];
        for (int i = 0; i < TRACED_HIDDEN_DIM; ++i)
            logits[j] += W.Wo.at(i,j) * h[i];
    }

    // Numerical-stable softmax
    float maxl = *std::max_element(logits.begin(), logits.end());
    float sumexp = 0.f;
    for (auto& v : logits) { v = std::exp(v - maxl); sumexp += v; }
    for (auto& v : logits) v /= sumexp;

    return static_cast<int>(std::max_element(logits.begin(), logits.end())
                             - logits.begin());
}

// ─────────────────────────────────────────────────────────────────────────────
//  One-step output-layer training (cross-entropy, gradient on W_o, b_o)
// ─────────────────────────────────────────────────────────────────────────────
void TracedPrefetcher::train_output(int k, int true_label_idx)
{
    if (true_label_idx < 0 || true_label_idx >= TRACED_NUM_LABELS) return;

    auto& h = gru_hidden[k];
    auto& W = gru_weights;

    // recompute softmax probabilities
    std::vector<float> logits(TRACED_NUM_LABELS, 0.f);
    for (int j = 0; j < TRACED_NUM_LABELS; ++j) {
        logits[j] = W.bo[j];
        for (int i = 0; i < TRACED_HIDDEN_DIM; ++i)
            logits[j] += W.Wo.at(i,j) * h[i];
    }
    float maxl = *std::max_element(logits.begin(), logits.end());
    float sumexp = 0.f;
    for (auto& v : logits) { v = std::exp(v - maxl); sumexp += v; }
    for (auto& v : logits) v /= sumexp;

    // gradient of cross-entropy:  dL/d logit_j = p_j - 1_{j==true}
    std::vector<float> dlogit(TRACED_NUM_LABELS);
    for (int j = 0; j < TRACED_NUM_LABELS; ++j)
        dlogit[j] = logits[j] - (j == true_label_idx ? 1.f : 0.f);

    // update W_o, b_o
    for (int i = 0; i < TRACED_HIDDEN_DIM; ++i)
        for (int j = 0; j < TRACED_NUM_LABELS; ++j)
            W.Wo.at(i,j) -= TRACED_LR * dlogit[j] * h[i];
    for (int j = 0; j < TRACED_NUM_LABELS; ++j)
        W.bo[j] -= TRACED_LR * dlogit[j];
}

// ─────────────────────────────────────────────────────────────────────────────
//  Full inference for one cluster → predicted raw delta
// ─────────────────────────────────────────────────────────────────────────────
int64_t TracedPrefetcher::predict_delta(int k)
{
    int label_idx = softmax_predict(k);
    return label_tables[k].get(label_idx);
}

// ─────────────────────────────────────────────────────────────────────────────
//  Compute the prefetch address for cluster k
// ─────────────────────────────────────────────────────────────────────────────
uint64_t TracedPrefetcher::prefetch_addr(uint64_t current_addr, int k)
{
    int64_t delta = predict_delta(k);
    if (delta == 0) return 0;
    // align to cache-line boundary
    int64_t pf = static_cast<int64_t>(current_addr) + delta * static_cast<int64_t>(TRACED_BLOCK_SIZE);
    if (pf <= 0) return 0;
    return static_cast<uint64_t>(pf);
}

// ─────────────────────────────────────────────────────────────────────────────
//  Main entry point: process one memory access
// ─────────────────────────────────────────────────────────────────────────────
void TracedPrefetcher::access(uint64_t pc, uint64_t addr)
{
    // ── 1. Build AccessFeature ──────────────────────────────────────────────
    uint64_t page   = addr / TRACED_PAGE_SIZE;
    uint64_t offset = (addr % TRACED_PAGE_SIZE) / TRACED_BLOCK_SIZE;

    // Compute delta from the last access in the cluster we'll assign to
    // (populated below after we know the cluster index)
    AccessFeature f;
    f.raw_pc     = pc;
    f.raw_page   = page;
    f.raw_offset = offset;

    // PC normalisation via hash-folding (Eq. 3)
    uint64_t hpc = pc;
    // XOR-fold to hash_bits
    for (int shift = TRACED_HASH_BITS; shift < 64; shift += TRACED_HASH_BITS)
        hpc ^= (pc >> shift);
    // FIX: use 1ull instead of 1u to avoid truncation when TRACED_HASH_BITS >= 32
    //      and to match the 64-bit hpc type throughout
    hpc &= (1ull << TRACED_HASH_BITS) - 1ull;
    f.pc = static_cast<float>(hpc) / static_cast<float>(1ull << TRACED_HASH_BITS);

    // page / offset normalisation
    f.page   = static_cast<float>(page   & 0xFFFFu) / 65535.f;
    f.offset = static_cast<float>(offset & 0x3Fu)   / 63.f;

    // ── 2. Dynamic clustering (Algorithm 1 – find phase) ───────────────────
    int cluster_idx = find_cluster(f);

    // Compute delta relative to previous tail of the assigned cluster
    if (!clusters[cluster_idx].empty()) {
        int64_t prev_addr = static_cast<int64_t>(
            clusters[cluster_idx].tail().raw_page * TRACED_PAGE_SIZE +
            clusters[cluster_idx].tail().raw_offset * TRACED_BLOCK_SIZE);
        int64_t cur_addr  = static_cast<int64_t>(page * TRACED_PAGE_SIZE
                                                 + offset * TRACED_BLOCK_SIZE);
        f.raw_delta = (cur_addr - prev_addr) / static_cast<int64_t>(TRACED_BLOCK_SIZE);
    } else {
        f.raw_delta = 0;
    }

    // Normalise delta: clamp to [-2^15, 2^15-1] then scale
    constexpr float DELTA_SCALE = 32768.f;
    float clamped = static_cast<float>(
        std::max(std::min(f.raw_delta, (int64_t)32767), (int64_t)-32768));
    f.delta = clamped / DELTA_SCALE;

    // Record label for training
    if (f.raw_delta != 0)
        label_tables[cluster_idx].record(f.raw_delta);

    // ── 3. Update adjacency (edge from last cluster → current cluster) ──────
    if (last_cluster_idx >= 0 && last_cluster_idx != cluster_idx) {
        adj[last_cluster_idx][cluster_idx] = 1.f;
        adj[cluster_idx][last_cluster_idx] = 1.f; // undirected
    }

    // Insert into cluster
    clusters[cluster_idx].append(f);
    last_cluster_idx = cluster_idx;

    // ── 4. Periodically run combination+alignment & renorm adjacency ────────
    ++access_count;
    if (access_count % 512 == 0) {
        combine_and_align();
        renorm_adj();
    }

    // ── 5. Build feature matrix ─────────────────────────────────────────────
    build_feat_mat();

    // ── 6. GCN forward ──────────────────────────────────────────────────────
    Matrix H = gcn_forward(feat_mat);  // [K × HIDDEN_DIM]

    // ── 7. GRU step for each cluster ────────────────────────────────────────
    for (int k = 0; k < TRACED_K; ++k) {
        std::vector<float> h_k(TRACED_HIDDEN_DIM);
        for (int d = 0; d < TRACED_HIDDEN_DIM; ++d)
            h_k[d] = H.at(k, d);
        gru_step(k, h_k);
    }

    // ── 8. Online training for current cluster ──────────────────────────────
    //  Find which label index corresponds to the observed delta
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

// =============================================================================
//  ChampSim prefetcher interface
//  Updated to match the modern ChampSim API (as in ip_stride.cc):
//    - champsim::address replaces uint64_t for addr/ip/evicted_addr
//    - access_type replaces uint8_t for type
//    - long replaces uint32_t for set/way
// =============================================================================
// Replace ONLY the bottom prefetcher interface section of
// prefetcher/tcgn_traced/tcgn_traced.cc with this code



void tcgn_traced::prefetcher_initialize()
{
}
static std::ofstream train_log("training_data.csv");


uint32_t tcgn_traced::prefetcher_cache_operate(
    champsim::address addr,
    champsim::address ip,
    uint8_t cache_hit,
    bool useful_prefetch,
    access_type type,
    uint32_t metadata_in)
{
    const uint64_t raw_addr = addr.to<uint64_t>();
    const uint64_t raw_ip = ip.to<uint64_t>();

    // =========================
    // Training data collection
    // =========================

    static uint64_t last_addr = 0;
    static int64_t last_delta = 0;

    int64_t delta = static_cast<int64_t>(raw_addr) -
                    static_cast<int64_t>(last_addr);

    uint64_t page = raw_addr / 4096;
    uint64_t offset = (raw_addr % 4096) / 64;

    // Write previous sample using current delta as label
    if (last_addr != 0) {
        train_log << raw_ip << ","
                  << last_delta << ","
                  << page << ","
                  << offset << ","
                  << delta << "\n";
    }

    last_addr = raw_addr;
    last_delta = delta;

    // =========================
    // Existing TRACED logic
    // =========================

    traced_state.access(raw_ip, raw_addr);

    int k = traced_state.last_cluster_idx;
    if (k < 0)
        return metadata_in;

    uint64_t raw_pf = traced_state.prefetch_addr(raw_addr, k);
    if (raw_pf == 0 || raw_pf == raw_addr)
        return metadata_in;

    int64_t diff = static_cast<int64_t>(raw_pf) -
                   static_cast<int64_t>(raw_addr);

    if (std::abs(diff) < static_cast<int64_t>(256 * TRACED_BLOCK_SIZE)) {
        champsim::address pf_addr{(raw_pf >> 6) << 6};
        prefetch_line(pf_addr, true, metadata_in);
    }

    return metadata_in;
}
uint32_t tcgn_traced::prefetcher_cache_fill(
    champsim::address addr,
    long set,
    long way,
    uint8_t prefetch,
    champsim::address evicted_addr,
    uint32_t metadata_in)
{
    return metadata_in;
}
void tcgn_traced::prefetcher_cycle_operate()
{
}

void tcgn_traced::prefetcher_final_stats()
{
    std::cout << "TRACED accesses processed = "
              << traced_state.access_count
              << std::endl;
}
