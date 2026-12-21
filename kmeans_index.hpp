#pragma once

#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <numeric>
#include <limits>
#include <stdexcept>
#include <utility>
#include <iostream>
#include <iomanip>
#include <chrono>

#if defined(__AVX2__)
#  include <immintrin.h>
#endif
#if defined(_OPENMP)
#  include <omp.h>
#endif

namespace kmi {

using Vec    = std::vector<float>;
using Matrix = std::vector<Vec>;

// ─────────────────────────────────────────────────────────────────────
// AVX2 helpers
// ─────────────────────────────────────────────────────────────────────
#if defined(__AVX2__)

inline float _hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_shuffle_ps(s, s, _MM_SHUFFLE(1, 0, 3, 2));
    s  = _mm_add_ps(s, sh);
    sh = _mm_shuffle_ps(s, s, _MM_SHUFFLE(2, 3, 0, 1));
    s  = _mm_add_ps(s, sh);
    return _mm_cvtss_f32(s);
}

[[gnu::target("avx2")]]
inline float sq_dist_avx(const float* a, const float* b, size_t d) {
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(a + i),
                                    _mm256_loadu_ps(b + i));
#  ifdef __FMA__
        acc = _mm256_fmadd_ps(diff, diff, acc);
#  else
        acc = _mm256_add_ps(acc, _mm256_mul_ps(diff, diff));
#  endif
    }
    float res = _hsum256_ps(acc);
    for (; i < d; ++i) { float t = a[i] - b[i]; res += t * t; }
    return res;
}

[[gnu::target("avx2")]]
inline float dot_avx(const float* a, const float* b, size_t d) {
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
#  ifdef __FMA__
        acc = _mm256_fmadd_ps(va, vb, acc);
#  else
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
#  endif
    }
    float res = _hsum256_ps(acc);
    for (; i < d; ++i) res += a[i] * b[i];
    return res;
}

[[gnu::target("avx2")]]
inline void add_inplace_avx(float* dst, const float* src, size_t d) {
    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        _mm256_storeu_ps(dst + i,
            _mm256_add_ps(_mm256_loadu_ps(dst + i),
                          _mm256_loadu_ps(src + i)));
    }
    for (; i < d; ++i) dst[i] += src[i];
}

#endif // __AVX2__

// ─────────────────────────────────────────────────────────────────────
// Unified dispatch: AVX2 or scalar
// ─────────────────────────────────────────────────────────────────────
inline float sq_dist_raw(const float* a, const float* b, size_t d) {
#if defined(__AVX2__)
    return sq_dist_avx(a, b, d);
#else
    float s = 0.0f;
    for (size_t i = 0; i < d; ++i) { float t = a[i] - b[i]; s += t * t; }
    return s;
#endif
}

inline float dot_raw(const float* a, const float* b, size_t d) {
#if defined(__AVX2__)
    return dot_avx(a, b, d);
#else
    float s = 0.0f;
    for (size_t i = 0; i < d; ++i) s += a[i] * b[i];
    return s;
#endif
}

inline float sq_dist(const Vec& a, const Vec& b) {
    return sq_dist_raw(a.data(), b.data(), a.size());
}

inline float euclidean(const Vec& a, const Vec& b) {
    return std::sqrt(sq_dist(a, b));
}

inline Matrix generate_vectors(int count, int dim) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> dist(0.0f, 1.0f);
    int c = std::abs(count);
    Matrix m(c, Vec(dim));
    for (int i = 0; i < c; ++i)
        for (int j = 0; j < dim; ++j)
            m[i][j] = dist(gen);
    return m;
}

// ─────────────────────────────────────────────────────────────────────
class KMeansIndex {
public:
    struct Config {
        int   num_neighbors = 10;      // сколько соседей возвращать
        int   n_clusters    = 1024;    // число кластеров k-means
        int   n_probe       = 16;      // сколько кластеров просматривать
        bool  verbose       = false;
        int   log_every     = 10;
        int   max_iter      = 25;
        float tol           = 1e-3f;
        int   init_sample   = 100000;
    };

    struct QueryResult {
        std::vector<int> indices;
        bool   exact_match = false;
        double max_abs     = 0.0;
        double max_rel     = 0.0;
        double recall      = 0.0;
    };

    struct Stats {
        long long queries     = 0;
        long long exact       = 0;
        long long fallbacks   = 0;
        long long total_ranks = 0;
        double    total_abs   = 0.0;
        double    total_rel   = 0.0;
        double    max_rel     = 0.0;
    };

    KMeansIndex() = default;
    explicit KMeansIndex(Config cfg) : cfg_(std::move(cfg)) {}
    KMeansIndex(int num_neighbors, int n_clusters, int n_probe) {
        cfg_.num_neighbors = num_neighbors;
        cfg_.n_clusters    = n_clusters;
        cfg_.n_probe       = n_probe;
    }

    Config&       config()       { return cfg_; }
    const Config& config() const { return cfg_; }

    bool  is_fitted() const { return fitted_; }
    int   dim()       const { return fitted_ ? (int)X_[0].size() : 0; }
    Stats stats()     const { return stats_; }
    void  reset_stats()     { stats_ = Stats{}; }

    // ─────────────────────────────────────────────────────────────────
    void fit(Matrix data) {
        X_ = std::move(data);
        int n = (int)X_.size();
        if (n < 1) throw std::runtime_error("empty data");
        int d = (int)X_[0].size();
        if (d < 1) throw std::runtime_error("empty data");
        // Validate all rows have the same dimension
        for (int i = 1; i < n; ++i) {
            if ((int)X_[i].size() != d)
                throw std::runtime_error("inconsistent vector dimensions");
        }

        int C = std::min(cfg_.n_clusters, n);
        std::mt19937 rng(42);

        auto t_init0 = std::chrono::steady_clock::now();
        if (cfg_.verbose) {
            int sn = n;
            if (cfg_.init_sample > 0 && cfg_.init_sample < n) sn = cfg_.init_sample;
            int cap = std::max(C * 40, 20000);
            if (sn > cap) sn = cap;
            std::cout << "[k-means] init (k-means++, sample=" << sn
                      << "): n=" << n << " d=" << d << " k=" << C << std::endl;
        }
        init_centroids(C, rng);
        labels_.assign(n, 0);
        if (cfg_.verbose) {
            auto t = std::chrono::steady_clock::now();
            std::cout << "[k-means] init done in " << std::fixed
                      << std::setprecision(2)
                      << std::chrono::duration<double>(t - t_init0).count() << "s\n";
        }

        auto t_start = std::chrono::steady_clock::now();

        Matrix             nc(C, Vec(d, 0.0f));
        std::vector<int>   cnt(C, 0);
        std::vector<float> cnorm2(C, 0.0f);

        for (int it = 0; it < cfg_.max_iter; ++it) {
            for (int j = 0; j < C; ++j)
                cnorm2[j] = dot_raw(centroids_[j].data(),
                                    centroids_[j].data(), (size_t)d);

            int changed = 0;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) reduction(+:changed)
#endif
            for (int i = 0; i < n; ++i) {
                const float* xi = X_[i].data();
                int   bj   = 0;
                float best = std::numeric_limits<float>::infinity();
                for (int j = 0; j < C; ++j) {
                    float v = cnorm2[j]
                            - 2.0f * dot_raw(xi, centroids_[j].data(),
                                             (size_t)d);
                    if (v < best) { best = v; bj = j; }
                }
                if (bj != labels_[i]) { changed++; labels_[i] = bj; }
            }

            for (int j = 0; j < C; ++j) {
                cnt[j] = 0;
                std::fill(nc[j].begin(), nc[j].end(), 0.0f);
            }
            for (int i = 0; i < n; ++i) {
                int j = labels_[i];
                cnt[j]++;
#if defined(__AVX2__)
                add_inplace_avx(nc[j].data(), X_[i].data(), (size_t)d);
#else
                for (int t = 0; t < d; ++t) nc[j][t] += X_[i][t];
#endif
            }
            for (int j = 0; j < C; ++j) {
                if (cnt[j] > 0) {
                    float inv = 1.0f / (float)cnt[j];
                    for (int t = 0; t < d; ++t) nc[j][t] *= inv;
                } else {
                    int far = 0; float md = -1.0f;
                    for (int i = 0; i < n; ++i) {
                        float d2 = sq_dist(X_[i], centroids_[labels_[i]]);
                        if (d2 > md) { md = d2; far = i; }
                    }
                    nc[j] = X_[far];
                }
            }

            float sh2 = 0.0f;
            for (int j = 0; j < C; ++j)
                for (int t = 0; t < d; ++t) {
                    float df = nc[j][t] - centroids_[j][t];
                    sh2 += df * df;
                }
            float shift = std::sqrt(sh2);
            centroids_.swap(nc);

            bool converged = (shift <= cfg_.tol) || (changed == 0);

            if (cfg_.verbose && (it % cfg_.log_every == 0 || converged)) {
                auto now = std::chrono::steady_clock::now();
                double el = std::chrono::duration<double>(now - t_start).count();
                std::cout << "[k-means] iter " << std::setw(3) << it
                          << "/" << cfg_.max_iter
                          << "  shift=" << std::scientific << std::setprecision(3) << shift
                          << "  changed=" << changed
                          << "  elapsed=" << std::fixed << std::setprecision(1) << el << "s\n";
            }
            if (converged) {
                if (cfg_.verbose) {
                    auto now = std::chrono::steady_clock::now();
                    std::cout << "[k-means] converged at iter " << it
                              << " (" << std::fixed << std::setprecision(2)
                              << std::chrono::duration<double>(now - t_start).count()
                              << "s)\n";
                }
                break;
            }
        }

        clusters_.assign(C, {});
        for (int i = 0; i < n; ++i) clusters_[labels_[i]].push_back(i);

        fitted_ = true;
        stats_  = Stats{};
    }

    // ─────────────────────────────────────────────────────────────────
    // query: возвращает индексы num_neighbors ближайших к q векторов
    // из исходного X_. v[0] — ближайший, v[1] — второй, и т.д.
    // ─────────────────────────────────────────────────────────────────
    std::vector<int> query(const Vec& q) {
        if (!fitted_) throw std::runtime_error("not fitted");
        if ((int)q.size() != dim()) throw std::runtime_error("dim mismatch");

        int n = (int)X_.size();
        int N = std::min(cfg_.num_neighbors, n);
        int C = (int)centroids_.size();
        int d = dim();
        const float* qp = q.data();

        // 1) P ближайших центроидов
        q_cd_.resize(C);
        for (int j = 0; j < C; ++j)
            q_cd_[j] = {sq_dist_raw(centroids_[j].data(), qp, (size_t)d), j};
        int probe = std::min(cfg_.n_probe, C);
        if (probe < C)
            std::nth_element(q_cd_.begin(), q_cd_.begin() + probe, q_cd_.end());

        // 2) кандидаты из этих кластеров
        q_cand_.clear();
        size_t est = (size_t)probe * (size_t)n / (size_t)std::max(C, 1);
        if (q_cand_.capacity() < est) q_cand_.reserve(est);
        for (int p = 0; p < probe; ++p)
            q_cand_.insert(q_cand_.end(),
                           clusters_[q_cd_[p].second].begin(),
                           clusters_[q_cd_[p].second].end());

        if ((int)q_cand_.size() < N) {
            stats_.fallbacks++;
            q_cand_.resize(n);
            std::iota(q_cand_.begin(), q_cand_.end(), 0);
        }

        // 3) top-N через max-heap
        q_heap_.clear();
        auto cmp = [](const std::pair<float,int>& a, const std::pair<float,int>& b) {
            return a.first < b.first;
        };
        for (int idx : q_cand_) {
            float d2 = sq_dist_raw(X_[idx].data(), qp, (size_t)d);
            if ((int)q_heap_.size() < N) {
                q_heap_.push_back({d2, idx});
                std::push_heap(q_heap_.begin(), q_heap_.end(), cmp);
            } else if (d2 < q_heap_.front().first) {
                std::pop_heap(q_heap_.begin(), q_heap_.end(), cmp);
                q_heap_.back() = {d2, idx};
                std::push_heap(q_heap_.begin(), q_heap_.end(), cmp);
            }
        }
        std::sort_heap(q_heap_.begin(), q_heap_.end(), cmp);

        std::vector<int> out(q_heap_.size());
        for (size_t i = 0; i < q_heap_.size(); ++i) out[i] = q_heap_[i].second;
        stats_.queries++;
        return out;
    }

    // ─────────────────────────────────────────────────────────────────
    // brute_query: точный перебор всех X_ (для верификации / сравнения)
    // Не трогает stats_. Возвращает тот же формат, что query().
    // ─────────────────────────────────────────────────────────────────
    std::vector<int> brute_query(const Vec& q) const {
        if (!fitted_) throw std::runtime_error("not fitted");
        if ((int)q.size() != dim()) throw std::runtime_error("dim mismatch");

        int n = (int)X_.size();
        int N = std::min(cfg_.num_neighbors, n);
        int d = dim();
        const float* qp = q.data();

        std::vector<std::pair<float,int>> d2(n);
        for (int i = 0; i < n; ++i)
            d2[i] = {sq_dist_raw(X_[i].data(), qp, (size_t)d), i};
        std::partial_sort(d2.begin(), d2.begin() + N, d2.end());

        std::vector<int> out(N);
        for (int i = 0; i < N; ++i) out[i] = d2[i].second;
        return out;
    }

    // ─────────────────────────────────────────────────────────────────
    // query_compare: query + сравнение с brute (для бенчмарка)
    // ВНИМАНИЕ: внутри вызывает query(), который увеличивает stats_.queries.
    // Один вызов query_compare = +2 к queries в stats().
    // ─────────────────────────────────────────────────────────────────
    QueryResult query_compare(const Vec& q) {
        if (!fitted_) throw std::runtime_error("not fitted");
        if ((int)q.size() != dim()) throw std::runtime_error("dim mismatch");

        int n = (int)X_.size();
        int N = std::min(cfg_.num_neighbors, n);
        int d = dim();
        const float* qp = q.data();

        // brute
        std::vector<std::pair<float,int>> bd(n);
        for (int i = 0; i < n; ++i)
            bd[i] = {sq_dist_raw(X_[i].data(), qp, (size_t)d), i};
        std::partial_sort(bd.begin(), bd.begin() + N, bd.end());
        std::vector<int>    b_idx(N);
        std::vector<double> b_dist(N);
        for (int i = 0; i < N; ++i) {
            b_idx[i]  = bd[i].second;
            b_dist[i] = std::sqrt((double)bd[i].first);
        }

        // smart
        std::vector<int> s_idx = query(q);
        int sm = (int)s_idx.size();
        std::vector<double> s_dist(sm);
        for (int i = 0; i < sm; ++i)
            s_dist[i] = std::sqrt((double)sq_dist_raw(X_[s_idx[i]].data(),
                                                      qp, (size_t)d));

        // recall@N
        std::vector<int> bs = b_idx, ss = s_idx;
        std::sort(bs.begin(), bs.end());
        std::sort(ss.begin(), ss.end());
        std::vector<int> inter;
        std::set_intersection(bs.begin(), bs.end(), ss.begin(), ss.end(),
                              std::back_inserter(inter));
        double recall = (double)inter.size() / (double)std::min(N, sm);

        int cmp = std::min(N, sm);
        bool exact = (b_idx == s_idx);
        QueryResult r;
        r.indices     = s_idx;
        r.exact_match = exact;
        r.recall      = recall;
        for (int i = 0; i < cmp; ++i) {
            double a   = std::max(s_dist[i] - b_dist[i], 0.0);
            double rel = (b_dist[i] > 1e-12) ? a / b_dist[i] : 0.0;
            if (a   > r.max_abs) r.max_abs = a;
            if (rel > r.max_rel) r.max_rel = rel;
            stats_.total_abs += a;
            stats_.total_rel += rel;
            if (rel > stats_.max_rel) stats_.max_rel = rel;
            stats_.total_ranks++;
        }
        stats_.queries++;
        if (exact) stats_.exact++;
        return r;
    }

private:
    Config cfg_;
    bool   fitted_ = false;
    Matrix X_;
    Matrix centroids_;
    std::vector<int> labels_;
    std::vector<std::vector<int>> clusters_;
    Stats stats_;

    mutable std::vector<std::pair<float,int>> q_cd_;
    mutable std::vector<int>                  q_cand_;
    mutable std::vector<std::pair<float,int>> q_heap_;

    void init_centroids(int C, std::mt19937& rng) {
        int n = (int)X_.size();
        int d = (int)X_[0].size();

        int sample_n = n;
        if (cfg_.init_sample > 0 && cfg_.init_sample < n)
            sample_n = cfg_.init_sample;
        int cap = std::max(C * 40, 20000);
        if (sample_n > cap) sample_n = cap;

        std::vector<int> sidx;
        if (sample_n < n) {
            sidx.resize(n);
            std::iota(sidx.begin(), sidx.end(), 0);
            std::shuffle(sidx.begin(), sidx.end(), rng);
            sidx.resize(sample_n);
        }
        auto pt = [&](int s) -> const Vec& {
            return sidx.empty() ? X_[s] : X_[sidx[s]];
        };

        centroids_.assign(C, Vec(d, 0.0f));
        std::uniform_int_distribution<int> uni(0, sample_n - 1);
        centroids_[0] = pt(uni(rng));

        std::vector<float> closest(sample_n,
                                   std::numeric_limits<float>::infinity());
        for (int i = 1; i < C; ++i) {
            const Vec& prev = centroids_[i - 1];
            for (int s = 0; s < sample_n; ++s) {
                float d2 = sq_dist(pt(s), prev);
                if (d2 < closest[s]) closest[s] = d2;
            }
            float total = 0.0f;
            for (float v : closest) total += v;

            int chosen = uni(rng);
            if (total > 0.0f) {
                std::uniform_real_distribution<float> u(0.0f, total);
                float r = u(rng), acc = 0.0f;
                for (int s = 0; s < sample_n; ++s) {
                    acc += closest[s];
                    if (acc >= r) { chosen = s; break; }
                }
            }
            centroids_[i] = pt(chosen);
        }
    }
};

} // namespace kmi
