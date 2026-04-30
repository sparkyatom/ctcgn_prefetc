#ifndef CTCGN_H
#define CTCGN_H

#include "modules.h"
#include "cache.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <vector>
#include <algorithm>
#include <numeric>
#include <limits>

// ═════════════════════════════════════════════════════════════════════════════
//  CTCGN  –  Confidence-Gated Temporal Graph Convolutional Network Prefetcher
//
//  Extension of TRACED (Temporal Recall with Adaptive Clustering and Edge
//  Detection) with a Confidence-Gated Prefetch (CGCP) post-processing layer.
//
//  Key additions (no changes to GCN/GRU weights or training):
//    1. Confidence score  C = P₁ − P₂   (margin of top-2 softmax probs)
//    2. Per-cluster EWMA accuracy tracker
//    3. Adaptive per-cluster threshold θᵢ ← α·θᵢ + (1−α)·(1−ClusterAcc)
//    4. Gate: suppress prefetch if C < θᵢ ; issue if C ≥ θᵢ
//    5. Multi-prefetch: also issue 2nd-best delta when C > θ_high (=0.75)
//
//  Reference slide deck: "CGCP: Confidence-Gated Cache Prefetching"
// ═════════════════════════════════════════════════════════════════════════════

// ─────────────────────────────────────────────────────────────────────────────
//  Hyper-parameters  (match TRACED Table 1 unless overridden below)
// ─────────────────────────────────────────────────────────────────────────────
static constexpr int      CTCGN_K            = 128;
static constexpr int      CTCGN_SEQ_LEN      = 128;
static constexpr int      CTCGN_NUM_LABELS   = 5;
static constexpr int      CTCGN_HIDDEN_DIM   = 64;
static constexpr int      CTCGN_HASH_BITS    = 16;
static constexpr int      CTCGN_FEAT_DIM     = 4;
static constexpr int      CTCGN_GCN_LAYERS   = 2;
static constexpr uint64_t CTCGN_PAGE_SIZE    = 4096;
static constexpr uint64_t CTCGN_BLOCK_SIZE   = 64;
static constexpr int      CTCGN_COMBINE_THRESH = 10;
static constexpr float    CTCGN_LR           = 0.001f;

// ── CGCP-specific hyper-parameters ───────────────────────────────────────────
// Initial per-cluster threshold (before EWMA has warmed up)
static constexpr float  CTCGN_THETA_INIT     = 0.30f;

// High-confidence threshold for multi-prefetch (§ Multi-prefetch)
static constexpr float  CTCGN_THETA_HIGH     = 0.75f;

// EWMA smoothing factor for the adaptive threshold update
//   θᵢ ← α·θᵢ + (1−α)·(1 − ClusterAccuracy)
static constexpr float  CTCGN_ALPHA_THETA    = 0.05f;

// EWMA smoothing factor for the per-cluster accuracy tracker
//   acc_ewma ← (1−α_acc)·acc_ewma + α_acc·was_correct
//   α = 1/500 ≈ effective window of ~500 predictions
static constexpr float  CTCGN_ALPHA_ACC      = 0.002f;

// ─────────────────────────────────────────────────────────────────────────────
//  Feature vector for one memory access
// ─────────────────────────────────────────────────────────────────────────────
struct CtcgnAccessFeature {
    float pc;
    float delta;
    float page;
    float offset;

    uint64_t raw_pc;
    int64_t  raw_delta;
    uint64_t raw_page;
    uint64_t raw_offset;
};

// ─────────────────────────────────────────────────────────────────────────────
//  Cluster – fixed-capacity deque of recent accesses
// ─────────────────────────────────────────────────────────────────────────────
struct CtcgnCluster {
    std::deque<CtcgnAccessFeature> entries;

    bool empty()  const { return entries.empty(); }
    int  size()   const { return static_cast<int>(entries.size()); }
    const CtcgnAccessFeature& tail() const { return entries.back(); }

    void append(const CtcgnAccessFeature& f) {
        entries.push_back(f);
        while (static_cast<int>(entries.size()) > CTCGN_SEQ_LEN * 2)
            entries.pop_front();
    }

    void extend(const CtcgnCluster& other) {
        for (auto& f : other.entries) append(f);
    }
};

// ─────────────────────────────────────────────────────────────────────────────
//  Label table: top-CTCGN_NUM_LABELS most-frequent raw deltas per cluster
// ─────────────────────────────────────────────────────────────────────────────
struct CtcgnLabelTable {
    std::array<std::pair<int64_t,int>, CTCGN_NUM_LABELS> labels{};
    int count = 0;

    void record(int64_t delta) {
        // If delta already tracked, increment its count and bubble up
        for (int i = 0; i < count; ++i) {
            if (labels[i].first == delta) {
                labels[i].second++;
                while (i > 0 && labels[i].second > labels[i-1].second) {
                    std::swap(labels[i], labels[i-1]);
                    --i;
                }
                return;
            }
        }
        // New delta: insert into a free slot or evict the least-frequent entry
        if (count < CTCGN_NUM_LABELS) {
            labels[count++] = {delta, 1};
            // Bubble new entry up to its sorted position
            int i = count - 1;
            while (i > 0 && labels[i].second > labels[i-1].second) {
                std::swap(labels[i], labels[i-1]);
                --i;
            }
        } else {
            // Find and replace the minimum-count entry
            int min_idx = 0;
            for (int i = 1; i < count; ++i)
                if (labels[i].second < labels[min_idx].second) min_idx = i;
            labels[min_idx] = {delta, 1};
            // FIX: bubble the replaced entry up to restore sort order
            int i = min_idx;
            while (i > 0 && labels[i].second > labels[i-1].second) {
                std::swap(labels[i], labels[i-1]);
                --i;
            }
        }
    }

    int64_t get(int i) const {
        if (i < count) return labels[i].first;
        return 0;
    }
};

// ─────────────────────────────────────────────────────────────────────────────
//  Dense matrix helper (row-major)
// ─────────────────────────────────────────────────────────────────────────────
struct CtcgnMatrix {
    int rows, cols;
    std::vector<float> data;

    CtcgnMatrix() : rows(0), cols(0) {}
    CtcgnMatrix(int r, int c, float init = 0.f)
        : rows(r), cols(c), data(r * c, init) {}

    float& at(int r, int c)       { return data[r * cols + c]; }
    float  at(int r, int c) const { return data[r * cols + c]; }
    void   zero() { std::fill(data.begin(), data.end(), 0.f); }
};

// ─────────────────────────────────────────────────────────────────────────────
//  GCN weight matrices  (two convolutional layers)
// ─────────────────────────────────────────────────────────────────────────────
struct CtcgnGCNWeights {
    CtcgnMatrix W0;   // [FEAT_DIM   × HIDDEN_DIM]
    CtcgnMatrix W1;   // [HIDDEN_DIM × HIDDEN_DIM]

    CtcgnGCNWeights() :
        W0(CTCGN_FEAT_DIM,   CTCGN_HIDDEN_DIM),
        W1(CTCGN_HIDDEN_DIM, CTCGN_HIDDEN_DIM)
    {
        auto xavier = [](CtcgnMatrix& m, int fan_in) {
            float bound = 1.f / std::sqrt(static_cast<float>(fan_in));
            uint32_t seed = 12345;
            for (auto& v : m.data) {
                seed = seed * 1664525u + 1013904223u;
                v = (static_cast<float>(seed >> 1)
                     / static_cast<float>(0x7FFFFFFFu) - 1.f) * bound;
            }
        };
        xavier(W0, CTCGN_FEAT_DIM);
        xavier(W1, CTCGN_HIDDEN_DIM);
    }
};

// ─────────────────────────────────────────────────────────────────────────────
//  GRU weight matrices
// ─────────────────────────────────────────────────────────────────────────────
struct CtcgnGRUWeights {
    CtcgnMatrix Wu, Wr, Wc;   // input  [HIDDEN_DIM × HIDDEN_DIM]
    CtcgnMatrix Uu, Ur, Uc;   // hidden [HIDDEN_DIM × HIDDEN_DIM]
    std::vector<float> bu, br, bc;

    CtcgnMatrix Wo;            // output [HIDDEN_DIM × NUM_LABELS]
    std::vector<float> bo;

    CtcgnGRUWeights() :
        Wu(CTCGN_HIDDEN_DIM, CTCGN_HIDDEN_DIM),
        Wr(CTCGN_HIDDEN_DIM, CTCGN_HIDDEN_DIM),
        Wc(CTCGN_HIDDEN_DIM, CTCGN_HIDDEN_DIM),
        Uu(CTCGN_HIDDEN_DIM, CTCGN_HIDDEN_DIM),
        Ur(CTCGN_HIDDEN_DIM, CTCGN_HIDDEN_DIM),
        Uc(CTCGN_HIDDEN_DIM, CTCGN_HIDDEN_DIM),
        bu(CTCGN_HIDDEN_DIM, 0.f),
        br(CTCGN_HIDDEN_DIM, 0.f),
        bc(CTCGN_HIDDEN_DIM, 0.f),
        Wo(CTCGN_HIDDEN_DIM, CTCGN_NUM_LABELS),
        bo(CTCGN_NUM_LABELS, 0.f)
    {
        auto xavier = [](CtcgnMatrix& m, int fan_in) {
            float bound = 1.f / std::sqrt(static_cast<float>(fan_in));
            uint32_t seed = 98765;
            for (auto& v : m.data) {
                seed = seed * 1664525u + 1013904223u;
                v = (static_cast<float>(seed >> 1)
                     / static_cast<float>(0x7FFFFFFFu) - 1.f) * bound;
            }
        };
        xavier(Wu, CTCGN_HIDDEN_DIM); xavier(Wr, CTCGN_HIDDEN_DIM);
        xavier(Wc, CTCGN_HIDDEN_DIM);
        xavier(Uu, CTCGN_HIDDEN_DIM); xavier(Ur, CTCGN_HIDDEN_DIM);
        xavier(Uc, CTCGN_HIDDEN_DIM);
        xavier(Wo, CTCGN_HIDDEN_DIM);
    }
};

// ─────────────────────────────────────────────────────────────────────────────
//  Result returned by the CGCP confidence prediction step
// ─────────────────────────────────────────────────────────────────────────────
struct CtcgnPredResult {
    int     top1_idx;       // label index with highest probability
    int     top2_idx;       // label index with second-highest probability
    float   confidence;     // C = P₁ − P₂
    int64_t delta1;         // raw delta for top-1
    int64_t delta2;         // raw delta for top-2
};

// ─────────────────────────────────────────────────────────────────────────────
//  CtcgnPrefetcher  –  all per-CACHE state
// ─────────────────────────────────────────────────────────────────────────────
struct CtcgnPrefetcher {
    // ── TRACED core ──────────────────────────────────────────────────────────
    std::array<CtcgnCluster,    CTCGN_K> clusters;
    std::array<CtcgnLabelTable, CTCGN_K> label_tables;

    CtcgnGCNWeights gcn_weights;
    CtcgnGRUWeights gru_weights;

    std::vector<std::vector<float>> gru_hidden;  // [K][HIDDEN_DIM]
    std::vector<std::vector<float>> adj;          // [K][K]
    std::vector<std::vector<float>> adj_norm;     // [K][K]
    CtcgnMatrix                     feat_mat;     // [K × FEAT_DIM]

    int      last_cluster_idx;
    uint64_t access_count;

    // ── CGCP confidence-gate state (per cluster) ──────────────────────────────
    //  θᵢ            adaptive prefetch threshold
    //  acc_ewma      exponential moving-average prediction accuracy ∈ [0,1]
    //  last_pred_delta  delta we issued for cluster i on the previous step
    //  has_pending_pred whether there is an unverified prediction for cluster i
    std::array<float,   CTCGN_K> cluster_theta;
    std::array<float,   CTCGN_K> cluster_acc_ewma;
    std::array<int64_t, CTCGN_K> cluster_last_pred_delta;
    std::array<bool,    CTCGN_K> cluster_has_pending_pred;

    // ── statistics (printed in final_stats) ──────────────────────────────────
    uint64_t stat_total_accesses;
    uint64_t stat_prefetch_suppressed;   // C < θ → no prefetch
    uint64_t stat_prefetch_single;       // θ ≤ C ≤ θ_high → 1 prefetch
    uint64_t stat_prefetch_multi;        // C > θ_high      → 2 prefetches
    uint64_t stat_pred_correct;
    uint64_t stat_pred_wrong;

    // ─────────────────────────────────────────────────────────────────────────
    CtcgnPrefetcher() :
        gru_hidden(CTCGN_K, std::vector<float>(CTCGN_HIDDEN_DIM, 0.f)),
        adj(CTCGN_K, std::vector<float>(CTCGN_K, 0.f)),
        adj_norm(CTCGN_K, std::vector<float>(CTCGN_K, 0.f)),
        feat_mat(CTCGN_K, CTCGN_FEAT_DIM),
        last_cluster_idx(-1),
        access_count(0),
        stat_total_accesses(0),
        stat_prefetch_suppressed(0),
        stat_prefetch_single(0),
        stat_prefetch_multi(0),
        stat_pred_correct(0),
        stat_pred_wrong(0)
    {
        // Self-loops
        for (int i = 0; i < CTCGN_K; ++i) adj[i][i] = 1.f;
        renorm_adj();

        // Initialise per-cluster CGCP state
        cluster_theta.fill(CTCGN_THETA_INIT);
        cluster_acc_ewma.fill(0.5f);   // neutral start
        cluster_last_pred_delta.fill(0);
        cluster_has_pending_pred.fill(false);
    }

    // ── internal helpers ──────────────────────────────────────────────────────
    void renorm_adj();
    float similarity(const CtcgnAccessFeature& a,
                     const CtcgnAccessFeature& b) const;

    // TRACED clustering
    int  find_cluster(const CtcgnAccessFeature& f);
    void combine_and_align();
    void build_feat_mat();

    // TRACED neural forward pass
    CtcgnMatrix gcn_forward(const CtcgnMatrix& X);
    void        gru_step(int k, const std::vector<float>& x_k);

    // ── CGCP-enhanced prediction ──────────────────────────────────────────────
    // Returns full softmax distribution, confidence C, and top-2 deltas.
    CtcgnPredResult softmax_predict_cgcp(int k) const;

    // ── CGCP accuracy + threshold update ─────────────────────────────────────
    // Called when cluster k observes a new real access with observed_delta.
    void update_cgcp_state(int k, int64_t observed_delta);

    // ── TRACED-compatible thin wrappers ──────────────────────────────────────
    int     softmax_predict(int k);
    int64_t predict_delta(int k);
    void    train_output(int k, int true_label_idx);

    // ── Main entry point ──────────────────────────────────────────────────────
    void access(uint64_t pc, uint64_t addr);
};

// ─────────────────────────────────────────────────────────────────────────────
//  ChampSim prefetcher class
// ─────────────────────────────────────────────────────────────────────────────


class Ctcgn : public champsim::modules::prefetcher {
public:
    explicit Ctcgn(CACHE* cache)
        : champsim::modules::prefetcher(cache) {}

    void prefetcher_initialize();

    uint32_t prefetcher_cache_operate(
        champsim::address addr,
        champsim::address ip,
        uint8_t cache_hit,
        bool useful_prefetch,
        access_type type,
        uint32_t metadata_in);

    uint32_t prefetcher_cache_fill(
        champsim::address addr,
        long set,
        long way,
        uint8_t prefetch,
        champsim::address evicted_addr,
        uint32_t metadata_in);

    void prefetcher_cycle_operate();
    void prefetcher_final_stats();

private:
    CtcgnPrefetcher state;
};

#endif // CTCGN_H
