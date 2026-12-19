#include <iostream>
#include <iomanip>
#include <numeric>
#include <string>
#include <vector>
#include <cmath>
#include <set>
#include <algorithm>
#include <stack>
#include <queue>
#include <map>
#include <climits>
#include <functional>
#include <deque>
#include <bitset>
#include <unordered_set>
#include <cstdlib>
#include <sstream>
#include <unordered_map>
#include <fstream>

using namespace std;

typedef long long ll;
typedef unsigned long long ull;
typedef long double ld;
typedef string str;
typedef pair<ll, ll> pll;
typedef pair<ld, ld> pld;

#define all(x) x.begin(), x.end()
#define allr(x) x.rbegin(), x.rend()
#define vec vector
#define fi first
#define se second
#define ins insert
#define pb push_back

const ll inf = LLONG_MAX;
const ll mod = 1e9 + 7;
const ld eps = 1e-9;

ll n;
vec<str> docs;
unordered_map<str, str> lemmas;

void load() {
    ifstream fin("lemmatization-en.txt");
    str base, form;
    while (fin >> base >> form) {
        lemmas[form] = base;
    }
}

void print(vec<ll>& a) {
    for (auto x : a)
        cout << x << '\n';
    cout << '\n';
}

bool cmp(pair<ll, ld>& a, pair<ll, ld>& b) {
    if (abs(a.second - b.second) > eps)
        return a.second > b.second;
    return a.first < b.first;
}

vec<str> adapt(str& text) {
    vec<str> res;
    str now;
    for (char c : text) {
        if (c >= 'A' && c <= 'Z')
            c += 32;
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'))
            now += c;
        else {
            if (!now.empty()) {
                if (lemmas.count(now))
                    res.pb(lemmas[now]);
                else
                    res.pb(now);
            }
            now = "";
        }
    }
    if (!now.empty()) {
        if (lemmas.count(now))
            res.pb(lemmas[now]);
        else
            res.pb(now);
    }
    return res;
}

struct FTS {
    unordered_map<str, vec<pll>> ind;
    vec<ll> lens;
    ld avg;
    ld k1 = 1.2, b = 0.75;
    void build() {
        lens.resize(n);
        avg = 0;
        for (ll i = 0; i < n; i++) {
            unordered_map<str, ll> wordcnt;
            vec<str> adaptdoc = adapt(docs[i]);
            lens[i] = adaptdoc.size();
            avg += lens[i];
            for (auto& word : adaptdoc)
                wordcnt[word]++;
            for (auto& wc : wordcnt) {
                str word = wc.fi;
                ll cnt = wc.se;
                ind[word].pb({i, cnt});
            }
        }
        avg /= docs.size();
    }
    vec<ll> search(str& query) {
        vec<str> q = adapt(query);
        vec<pair<ll, ld>> cnt(n);
        for (int i = 0; i < n; i++) {
            cnt[i] = {i, 0.0};
        }
        for (auto& word : q) {
            if (!ind.count(word)) continue;
            ll df = ind[word].size();
            ld idf = log((n - df + 0.5) / (df + 0.5) + 1);
            for (auto& p : ind[word]) {
                ll doc_id = p.fi;
                ll tf = p.se;
                cnt[doc_id].se += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * lens[doc_id] / avg));
            }
        }
        sort(all(cnt), cmp);
        vec<ll> res(n);
        for (int i = 0; i < n; i++)
            res[i] = cnt[i].fi;
        return res;
    }
};

signed main() {
    ios_base::sync_with_stdio(0);
    cin.tie(0);
    cout.tie(0);
    load();
    cin >> n;
    cin.ignore();
    docs.resize(n);
    for (ll i = 0; i < n; i++) {
        getline(cin, docs[i]);
    }
    FTS fts;
    fts.build();
    ll q;
    cin >> q;
    cin.ignore();
    while (q--) {
        str query;
        getline(cin, query);
        vec<ll> res = fts.search(query);
        print(res);
    }
    return 0;
}
