#pragma once

#include <cstddef>
#include <string>
#include <vector>

using Embedding = std::vector<float>;

struct Document {
    std::string id;
    std::string text;
};

struct Query {
    std::string text;
    Embedding embedding;
};

struct Hit {
    std::string id;
    float score;
};

using SearchResult = std::vector<Hit>;

class Searcher {
public:
    virtual ~Searcher() = default;
    virtual SearchResult search(const Query& query, std::size_t k) const = 0;
};
