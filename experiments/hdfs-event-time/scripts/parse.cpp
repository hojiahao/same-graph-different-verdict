// Read HDFS.log on stdin. All intermediate identifiers are used only for aggregation.
#include <algorithm>
#include <charconv>
#include <cctype>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
using namespace std;

struct Event { int time; unsigned type; };
struct Block { long long id; bool anomaly; vector<Event> events; string split; };
struct Template {
    string key;
    unsigned output_id = 0;
    bool observed_in_training = false;
};

int pair_of_digits(string_view s, size_t i) {
    if (!isdigit(static_cast<unsigned char>(s[i])) || !isdigit(static_cast<unsigned char>(s[i+1])))
        throw runtime_error("Malformed date/time");
    return (s[i] - '0') * 10 + s[i+1] - '0';
}
int timestamp(string_view line) {
    static string previous_date;
    static int day_epoch;
    if (line.size() < 16 || line[6] != ' ' || line[13] != ' ') throw runtime_error("Missing timestamp");
    const auto date = line.substr(0,6);
    if (date != previous_date) {
        tm day{}; day.tm_year = 100 + pair_of_digits(date,0); day.tm_mon = pair_of_digits(date,2)-1; day.tm_mday=pair_of_digits(date,4);
        day_epoch = static_cast<int>(timegm(&day));
        previous_date = string(date);
    }
    return day_epoch + pair_of_digits(line,7)*3600 + pair_of_digits(line,9)*60 + pair_of_digits(line,11);
}
// A training-independent lexical parser: logger, level and first ten message fields.
// Fields containing a digit or path separator are masked in full. The finite
// event-token vocabulary is learnt from eligible train-normal windows below.
string signature(const string& line) {
    size_t p = line.find(' ',14);
    if (p == string::npos) throw runtime_error("Missing logger");
    unsigned fields = 0;
    string result; result.reserve(130);
    while (++p < line.size() && fields < 12) {
        while (p < line.size() && line[p] == ' ') ++p;
        size_t start = p;
        bool mask = false;
        while (p < line.size() && line[p] != ' ') {
            const char c = line[p++];
            if (c == '/' || (c >= '0' && c <= '9')) mask = true;
        }
        if (p == start) break;
        if (fields++) result += ' ';
        if (mask) result += "<*>";
        else result.append(line,start,p-start);
    }
    return result;
}

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        cerr << "Usage: parse LABELS.csv OUTPUT_DIRECTORY [WINDOW_SECONDS] < HDFS.log\n";
        return 1;
    }
    int window = 60;
    if (argc == 4) {
        const string_view arg = argv[3];
        const auto result = from_chars(arg.data(), arg.data()+arg.size(), window);
        if (result.ec != errc() || result.ptr != arg.data()+arg.size() || window <= 0) {
            cerr << "WINDOW_SECONDS must be a positive integer\n";
            return 1;
        }
    }
    ios_base::sync_with_stdio(false);
    cin.tie(nullptr);
    const string dir = argv[2];
    ifstream label_file(argv[1]);
    string line;
    if (!getline(label_file,line) || line.find("BlockId,Label") == string::npos) throw runtime_error("Unexpected labels header");
    unordered_map<long long,unsigned> index;
    index.reserve(600000);
    vector<Block> blocks;
    blocks.reserve(600000);
    while (getline(label_file,line)) {
        if (!line.empty() && line.back()=='\r') line.pop_back();
        size_t comma=line.find(',');
        if (comma == string::npos || line.compare(0,4,"blk_") != 0) throw runtime_error("Invalid label record");
        long long id{};
        auto res=from_chars(line.data()+4,line.data()+comma,id);
        const string label=line.substr(comma+1);
        if (res.ec!=errc() || res.ptr!=line.data()+comma || (label!="Anomaly" && label!="Normal") || !index.emplace(id,blocks.size()).second)
            throw runtime_error("Invalid or duplicated label");
        blocks.push_back({id,label=="Anomaly",{},{}});
    }
    vector<Template> types;
    unordered_map<string,unsigned> keys;
    set<long long> unlabelled;
    long long rows=0,no_block=0,multiblock=0,inversions=0,relations=0,repeat_mentions=0;
    int min_time=numeric_limits<int>::max(),max_time=0,previous=0;
    while (getline(cin,line)) {
        ++rows;
        if (!line.empty() && line.back()=='\r') line.pop_back();
        int t=timestamp(line);
        inversions += t<previous;
        previous=t; min_time=min(t,min_time); max_time=max(t,max_time);
        vector<long long> ids;
        size_t p=0;
        while ((p=line.find("blk_",p))!=string::npos) {
            p+=4;
            long long id{};
            auto res=from_chars(line.data()+p,line.data()+line.size(),id);
            if (res.ec == errc::invalid_argument) continue;
            if (res.ec != errc()) throw runtime_error("Block ID out of range");
            p=res.ptr-line.data();
            if (find(ids.begin(),ids.end(),id) == ids.end()) ids.push_back(id);
            else ++repeat_mentions;
        }
        if (ids.empty()) { ++no_block; continue; }
        multiblock += ids.size() > 1;
        const auto key=signature(line);
        const auto [found,is_new]=keys.emplace(key,types.size());
        if (is_new) types.push_back({key,0,false});
        for (const auto id: ids) {
            auto block=index.find(id);
            if (block==index.end()) { unlabelled.insert(id); continue; }
            blocks[block->second].events.push_back({t,found->second});
            ++relations;
        }
    }
    if (cin.bad() || !rows || !relations) throw runtime_error("Failed reading HDFS.log");
    if (window > numeric_limits<int>::max() - max_time)
        throw runtime_error("Window end would overflow the timestamp");
    // Half-open time segments. The end is one second past the final observed timestamp.
    int end=max_time+1, c50=min_time+(end-min_time)/2, c70=min_time+(end-min_time)*7LL/10;
    map<pair<string,bool>,long long> inside_ties;
    ofstream ties(dir+"/window-order-ties.csv");
    ofstream audit(dir+"/block-audit.csv"), meta(dir+"/intake.csv"), vocabulary(dir+"/vocabulary.csv");
    if (!audit || !meta || !vocabulary) throw runtime_error("Output directory unavailable");
    audit<<"block_id,label,first_ts,last_ts,window_events,lifetime_events,status\n";
    for (auto& b:blocks) {
        if (b.events.empty()) {audit<<"blk_"<<b.id<<','<<b.anomaly<<",,,0,0,label_without_events\n";continue;}
        stable_sort(b.events.begin(),b.events.end(),[](auto a, auto c){return a.time<c.time;});
        const int start=b.events.front().time, last=b.events.back().time, ready=start+window;
        const auto until=upper_bound(b.events.begin(),b.events.end(),ready,[](int x,auto e){return x<e.time;});
        const auto count=until-b.events.begin();
        string segment=start<c50?"train":(start<c70?"cal":"test");
        const int boundary=segment=="train"?c50:(segment=="cal"?c70:end);
        string status=segment;
        if (ready>=boundary) status=segment+"_window_crosses_end";
        else if (segment!="test" && last>=boundary) status=segment+"_lifetime_crosses_end";
        else b.split=segment;
        if (!b.split.empty()) {
            bool tie=false;
            for (auto e=b.events.begin()+1;e!=until;++e) tie = tie || (e->time==(e-1)->time);
            inside_ties[{b.split,b.anomaly}] += tie;
        }
        if (b.split=="train" && !b.anomaly)
            for (auto e=b.events.begin();e!=until;++e) types[e->type].observed_in_training=true;
        audit<<"blk_"<<b.id<<','<<b.anomaly<<','<<start<<','<<last<<','<<count<<','<<b.events.size()<<','<<status<<'\n';
        b.events.erase(until,b.events.end());
    }
    ties<<"split,label,blocks_with_internal_event_ties\n";
    for (const auto& entry:inside_ties) ties<<entry.first.first<<','<<entry.first.second<<','<<entry.second<<'\n';
    vector<unsigned> known;
    for (unsigned i=0;i<types.size();++i) if (types[i].observed_in_training) known.push_back(i);
    sort(known.begin(),known.end(),[&](unsigned a,unsigned b){return types[a].key<types[b].key;});
    vocabulary<<"token_id,signature\n0,UNKNOWN\n";
    for (unsigned i=0;i<known.size();++i) {
        auto &entry=types[known[i]];
        entry.output_id=i+1;
        vocabulary<<entry.output_id<<",\"";
        for (char c:entry.key) { if (c=='"') vocabulary<<'"'; vocabulary<<c; }
        vocabulary<<"\"\n";
    }
    meta<<"key,value\nrows,"<<rows<<"\nraw_labelled_blocks,"<<blocks.size()<<"\nunlabelled_ids,"<<unlabelled.size()<<"\nno_block_rows,"<<no_block<<"\nmultiblock_rows,"<<multiblock<<"\nrepeat_mentions_in_row,"<<repeat_mentions<<"\nlabelled_event_links,"<<relations<<"\nraw_time_inversions,"<<inversions<<"\nfirst_ts,"<<min_time<<"\ncal_start,"<<c50<<"\ntest_start,"<<c70<<"\nend_exclusive,"<<end<<"\ntraining_vocabulary_size,"<<known.size()<<"\n";
    vector<const Block*> eligible;
    for (const auto& b:blocks) if (!b.split.empty()) eligible.push_back(&b);
    sort(eligible.begin(),eligible.end(),[](const Block* a,const Block* b){
        if (a->events.front().time!=b->events.front().time) return a->events.front().time<b->events.front().time;
        return a->id<b->id;
    });
    cout<<"block_id,split,label,ready_ts,events\n";
    for (const auto b:eligible) {
        cout<<"blk_"<<b->id<<','<<b->split<<','<<b->anomaly<<','<<b->events.front().time+window<<',';
        for (unsigned i=0;i<b->events.size();++i) {
            if (i) cout<<' ';
            cout<<types[b->events[i].type].output_id;
        }
        cout<<'\n';
    }
    if (!cout || !meta || !vocabulary || !audit) throw runtime_error("Failed writing derived data");
}
