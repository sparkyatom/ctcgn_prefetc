#ifndef TRACED_H
#define TRACED_H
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

// ─────────────────────────────────────────────────────────────────────────────
//  Hyper-parameters (match Table 1 of the paper)
// ─────────────────────────────────────────────────────────────────────────────
static constexpr int    TRACED_K            = 128;   // number of clusters
static constexpr int    TRACED_SEQ_LEN      = 128;   // cluster / sequence length  (L)
static constexpr int    TRACED_NUM_LABELS   = 5;     // top-5 historical deltas kept per cluster
static constexpr int    TRACED_HIDDEN_DIM   = 64;    // GRU / GCN hidden size
static constexpr int    TRACED_HASH_BITS    = 16;    // hash_bits for PC normalisation
static constexpr int    TRACED_FEAT_DIM     = 4;     // PC, Delta, Page, Offset
static constexpr int    TRACED_GCN_LAYERS   = 2;     // two-layer GCN
static constexpr uint64_t TRACED_PAGE_SIZE  = 4096;  // bytes
static constexpr uint64_t TRACED_BLOCK_SIZE = 64;    // cache-line bytes

// Combination threshold: clusters with fewer than this many entries are
// candidates for merging (§3.2 "Combination and Alignment")
static constexpr int    TRACED_COMBINE_THRESH = 10;

// Learning rate for online weight updates
static constexpr float  TRACED_LR           = 0.001f;

// ─────────────────────────────────────────────────────────────────────────────
//  Feature vector for one memory access
// ─────────────────────────────────────────────────────────────────────────────
struct AccessFeature {
    float pc;      // normalised PC  ∈ [0,1]
    float delta;   // normalised delta
    float page;    // normalised page number
    float offset;  // normalised page offset

    // raw values kept for address reconstruction
    uint64_t raw_pc;
    int64_t  raw_delta;
    uint64_t raw_page;
    uint64_t raw_offset;
};

// ─────────────────────────────────────────────────────────────────────────────
//  One cluster  – implemented as a fixed-capacity deque
// ─────────────────────────────────────────────────────────────────────────────
struct Cluster {
    std::deque<AccessFeature> entries;

    bool empty()  const { return entries.empty(); }
    int  size()   const { return static_cast<int>(entries.size()); }

    const AccessFeature& tail() const { return entries.back(); }

    void append(const AccessFeature& f) {
        entries.push_back(f);
        // keep only the most recent SEQ_LEN entries to bound memory
        while (static_cast<int>(entries.size()) > TRACED_SEQ_LEN * 2)
            entries.pop_front();
    }

    void extend(const Cluster& other) {
        for (auto& f : other.entries)
            append(f);
    }
};

// ─────────────────────────────────────────────────────────────────────────────
//  Label table: top-TRACED_NUM_LABELS most-frequent raw deltas
// ─────────────────────────────────────────────────────────────────────────────
struct LabelTable {
    // (delta, frequency) pairs
    std::array<std::pair<int64_t,int>, TRACED_NUM_LABELS> labels{};
    int count = 0;

    void record(int64_t delta) {
        // look for existing entry
        for (int i = 0; i < count; ++i) {
            if (labels[i].first == delta) {
                labels[i].second++;
                // bubble up
                while (i > 0 && labels[i].second > labels[i-1].second) {
                    std::swap(labels[i], labels[i-1]);
                    --i;
                }
                return;
            }
        }
        // new entry
        if (count < TRACED_NUM_LABELS) {
            labels[count++] = {delta, 1};
        } else {
            // replace least-frequent
            int min_idx = 0;
            for (int i = 1; i < count; ++i)
                if (labels[i].second < labels[min_idx].second) min_idx = i;
            labels[min_idx] = {delta, 1};
        }
    }

    // return the i-th delta (for softmax class i)
    int64_t get(int i) const {
        if (i < count) return labels[i].first;
        return 0;
    }
};

// ─────────────────────────────────────────────────────────────────────────────
//  Minimal dense-matrix helpers  (row-major, heap-allocated)
// ─────────────────────────────────────────────────────────────────────────────
struct Matrix {
    int rows, cols;
    std::vector<float> data;

    Matrix() : rows(0), cols(0) {}
    Matrix(int r, int c, float init = 0.f)
        : rows(r), cols(c), data(r * c, init) {}

    float& at(int r, int c)       { return data[r * cols + c]; }
    float  at(int r, int c) const { return data[r * cols + c]; }

    void zero() { std::fill(data.begin(), data.end(), 0.f); }
};

// ─────────────────────────────────────────────────────────────────────────────
//  GCN weight matrices  (two convolutional layers)
// ─────────────────────────────────────────────────────────────────────────────
struct GCNWeights {
    // Layer 0: FEAT_DIM  -> HIDDEN_DIM
    Matrix W0;  // [FEAT_DIM , HIDDEN_DIM]
    // Layer 1: HIDDEN_DIM -> HIDDEN_DIM
    Matrix W1;  // [HIDDEN_DIM, HIDDEN_DIM]

    GCNWeights() :
        W0(TRACED_FEAT_DIM,   TRACED_HIDDEN_DIM),
        W1(TRACED_HIDDEN_DIM, TRACED_HIDDEN_DIM)
    {
        // Xavier-like initialisation: U(-1/sqrt(fan_in), +1/sqrt(fan_in))
        auto xavier = [](Matrix& m, int fan_in) {
            float bound = 1.f / std::sqrt(static_cast<float>(fan_in));
            uint32_t seed = 12345;
            for (auto& v : m.data) {
                seed = seed * 1664525u + 1013904223u;
                v = (static_cast<float>(seed >> 1) / static_cast<float>(0x7FFFFFFFu) - 1.f) * bound;
            }
        };
        xavier(W0, TRACED_FEAT_DIM);
        xavier(W1, TRACED_HIDDEN_DIM);
    }
};

// ─────────────────────────────────────────────────────────────────────────────
//  GRU weight matrices
//  Gates: update (u), reset (r), cell (c)
//  Input dimension = HIDDEN_DIM (output of GCN)
//  Hidden dimension = HIDDEN_DIM
// ─────────────────────────────────────────────────────────────────────────────
struct GRUWeights {
    // W_[u/r/c] : [HIDDEN_DIM, HIDDEN_DIM]  (for input)
    // U_[u/r/c] : [HIDDEN_DIM, HIDDEN_DIM]  (for hidden)
    // b_[u/r/c] : [HIDDEN_DIM]
    Matrix Wu, Wr, Wc;
    Matrix Uu, Ur, Uc;
    std::vector<float> bu, br, bc;

    // Output: W_o [HIDDEN_DIM, NUM_LABELS], b_o [NUM_LABELS]
    Matrix Wo;
    std::vector<float> bo;

    GRUWeights() :
        Wu(TRACED_HIDDEN_DIM, TRACED_HIDDEN_DIM),
        Wr(TRACED_HIDDEN_DIM, TRACED_HIDDEN_DIM),
        Wc(TRACED_HIDDEN_DIM, TRACED_HIDDEN_DIM),
        Uu(TRACED_HIDDEN_DIM, TRACED_HIDDEN_DIM),
        Ur(TRACED_HIDDEN_DIM, TRACED_HIDDEN_DIM),
        Uc(TRACED_HIDDEN_DIM, TRACED_HIDDEN_DIM),
        bu(TRACED_HIDDEN_DIM, 0.f),
        br(TRACED_HIDDEN_DIM, 0.f),
        bc(TRACED_HIDDEN_DIM, 0.f),
        Wo(TRACED_HIDDEN_DIM, TRACED_NUM_LABELS),
        bo(TRACED_NUM_LABELS, 0.f)
    {
        auto xavier = [](Matrix& m, int fan_in) {
            float bound = 1.f / std::sqrt(static_cast<float>(fan_in));
            uint32_t seed = 98765;
            for (auto& v : m.data) {
                seed = seed * 1664525u + 1013904223u;
                v = (static_cast<float>(seed >> 1) / static_cast<float>(0x7FFFFFFFu) - 1.f) * bound;
            }
        };
        xavier(Wu, TRACED_HIDDEN_DIM); xavier(Wr, TRACED_HIDDEN_DIM); xavier(Wc, TRACED_HIDDEN_DIM);
        xavier(Uu, TRACED_HIDDEN_DIM); xavier(Ur, TRACED_HIDDEN_DIM); xavier(Uc, TRACED_HIDDEN_DIM);
        xavier(Wo, TRACED_HIDDEN_DIM);
    }
};

// ─────────────────────────────────────────────────────────────────────────────
//  The full TRACED prefetcher state
// ─────────────────────────────────────────────────────────────────────────────
struct TracedPrefetcher {
    // Dynamic clustering
    std::array<Cluster,   TRACED_K> clusters;
    std::array<LabelTable,TRACED_K> label_tables;

    // Model weights
    GCNWeights gcn_weights;
    GRUWeights gru_weights;

    // GRU hidden state per cluster  [K × HIDDEN_DIM]
    std::vector<std::vector<float>> gru_hidden;  // [K][HIDDEN_DIM]

    // Adjacency matrix (binary, K×K)
    std::vector<std::vector<float>> adj;          // [K][K]

    // Normalised adjacency  Â = D^{-1/2} A D^{-1/2}  (symmetric)
    std::vector<std::vector<float>> adj_norm;

    // Feature matrix for the current time-step  [K × FEAT_DIM]
    Matrix feat_mat;

    // Track last cluster index to build edges
    int last_cluster_idx;

    // Access counter for periodic adjacency renormalisation
    uint64_t access_count;

    TracedPrefetcher() :
        gru_hidden(TRACED_K, std::vector<float>(TRACED_HIDDEN_DIM, 0.f)),
        adj(TRACED_K, std::vector<float>(TRACED_K, 0.f)),
        adj_norm(TRACED_K, std::vector<float>(TRACED_K, 0.f)),
        feat_mat(TRACED_K, TRACED_FEAT_DIM),
        last_cluster_idx(-1),
        access_count(0)
    {
        // Self-loops in adjacency
        for (int i = 0; i < TRACED_K; ++i)
            adj[i][i] = 1.f;
        renorm_adj();
    }

    // ── helpers ──────────────────────────────────────────────────────────────
    void renorm_adj();
    float similarity(const AccessFeature& a, const AccessFeature& b) const;

    // Dynamic clustering (Algorithm 1)
    int  find_cluster(const AccessFeature& f);
    void combine_and_align();

    // Build feature matrix from cluster tails
    void build_feat_mat();

    // GCN forward (Eq. 5):  H = σ( Â · ReLU( Â · X · W0 ) · W1 )
    // Returns [K × HIDDEN_DIM]
    Matrix gcn_forward(const Matrix& X);

    // GRU step for cluster k (Eq. 6)
    void gru_step(int k, const std::vector<float>& x_k);

    // Softmax + argmax → best label index (Eq. 7)
    int  softmax_predict(int k);

    // Full inference: returns predicted delta for cluster k
    int64_t predict_delta(int k);

    // Training: one-step gradient for the softmax output layer (cross-entropy)
    void train_output(int k, int true_label_idx);

    // Process one access
    void access(uint64_t pc, uint64_t addr);

    // Issue prefetch – returns the prefetch address (0 if no prefetch)
    uint64_t prefetch_addr(uint64_t current_addr, int cluster_idx);
};
class tcgn_traced : public champsim::modules::prefetcher {
public:

    explicit tcgn_traced(CACHE* cache)
        : champsim::modules::prefetcher(cache) {}

   void prefetcher_initialize() ;

uint32_t prefetcher_cache_operate(
    champsim::address addr,
    champsim::address ip,
    uint8_t cache_hit,
    bool useful_prefetch,
    access_type type,
    uint32_t metadata_in

) ;

uint32_t prefetcher_cache_fill(
    champsim::address addr,
    long set,
    long way,
    uint8_t prefetch,
    champsim::address evicted_addr,
    uint32_t metadata_in
) ;

void prefetcher_cycle_operate() ;

void prefetcher_final_stats() ;

private:
    TracedPrefetcher traced_state;
};
#endif // TRACED_H
