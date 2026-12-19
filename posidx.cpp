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
    str now, phrase;
    bool flag = false;
    text += ' ';
    for (char c : text) {
        if (c >= 'A' && c <= 'Z')
            c += 32;
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'))
            now += c;
        else {
            if (!now.empty()) {
                str w = now;
                if (lemmas.count(now))
                    w = lemmas[now];
                if (flag) {
                    if (!phrase.empty())
                        phrase += " ";
                    phrase += w;
                }
                else
                    res.pb(w);
                now = "";
            }
            if (c == '"') {
                if (flag && !phrase.empty())
                    res.pb(phrase);
                phrase = "";
                flag = !flag;
            }
        }
    }
    text.pop_back();
    return res;
}

struct FTS {
    unordered_map<str, vec<pair<ll, vec<ll>>>> ind;
    vec<ll> lens;
    ld avg;
    ld k1 = 1.2, b = 0.75;
    void build() {
        lens.resize(n);
        avg = 0;
        for (ll i = 0; i < n; i++) {
            unordered_map<str, vec<ll>> wordpos;
            vec<str> adaptdoc = adapt(docs[i]);
            lens[i] = adaptdoc.size();
            avg += lens[i];
            for (ll j = 0; j < adaptdoc.size(); j++)
                wordpos[adaptdoc[j]].pb(j);
            for (auto& wp : wordpos) {
                str word = wp.fi;
                ind[word].pb({i, wp.se});
            }
        }
        if (n > 0)
            avg /= n;
    }
    vec<pll> get_phrase(str& phrase) {
        vec<str> words;
        stringstream ss(phrase);
        str w;
        while (ss >> w)
            words.pb(w);
        if (words.empty() || !ind.count(words[0]))
            return {};
        vec<pll> res;
        for (auto& p : ind[words[0]]) {
            ll doc_id = p.fi;
            vec<ll>& first_pos = p.se;
            vec<ll> other_idx;
            bool ok = true;
            for (ll k = 1; k < (ll)words.size(); k++) {
                if (!ind.count(words[k])) {
                    ok = false;
                    break;
                }
                auto& postings = ind[words[k]];
                ll l = 0, r = (ll)postings.size() - 1, idx = -1;
                while (l <= r) {
                    ll m = (l + r) / 2;
                    if (postings[m].fi == doc_id) {
                        idx = m;
                        break;
                    }
                    if (postings[m].fi < doc_id)
                        l = m + 1;
                    else
                        r = m - 1;
                }
                if (idx == -1) {
                    ok = false;
                    break;
                }
                other_idx.pb(idx);
            }
            if (!ok)
                continue;
            ll cnt_phrase = 0;
            for (ll st : first_pos) {
                bool match = true;
                for (ll k = 0; k < (ll)other_idx.size(); k++) {
                    auto& v = ind[words[k + 1]][other_idx[k]].se;
                    if (!binary_search(all(v), st + k + 1)) {
                        match = false;
                        break;
                    }
                }
                if (match)
                    cnt_phrase++;
            }
            if (cnt_phrase > 0)
                res.pb({doc_id, cnt_phrase});
        }
        return res;
    }
    vec<ll> search(str& query) {
        vec<str> q = adapt(query);
        vec<pair<ll, ld>> cnt(n);
        for (int i = 0; i < n; i++) {
            cnt[i] = {i, 0.0};
        }
        if (avg == 0) {
            vec<ll> res(n);
            for (int i = 0; i < n; i++)
                res[i] = i;
            return res;
        }
        for (auto& word : q) {
            if (word.find(' ') == str::npos) {
                if (!ind.count(word)) continue;
                ll df = ind[word].size();
                ld idf = log((n - df + 0.5) / (df + 0.5) + 1);
                for (auto& p : ind[word]) {
                    ll doc_id = p.fi;
                    ll tf = p.se.size();
                    cnt[doc_id].se += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * lens[doc_id] / avg));
                }
            } else {
                vec<pll> matches = get_phrase(word);
                if (matches.empty()) continue;
                ll df = matches.size();
                ld idf = log((n - df + 0.5) / (df + 0.5) + 1);
                for (auto& p : matches) {
                    ll doc_id = p.fi;
                    ll tf = p.se;
                    cnt[doc_id].se += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * lens[doc_id] / avg));
                }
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
