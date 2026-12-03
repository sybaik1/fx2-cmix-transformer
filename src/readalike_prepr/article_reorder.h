#ifndef ARTICLE_REORDER_H 
#define ARTICLE_REORDER_H 


#include <algorithm>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>
#include <cstdio>

#define NUM_OF_ARTICLES 243425

struct Accumulator {
  int id;
  int start;
  int end;
   #ifdef DUMPARTICLE
  std::string title;
  std::string infobox;
  std::string redirect;
  #endif
};

enum ParserState {
  expect_page = 0,
  expect_id,
  expect_pageend
};

int line_count = 0;
static char s[8192*8];
const char *patterns1[] = { "<page>", "<id>", "</page>" };
const int transitions1[3] = { expect_id, expect_pageend, expect_page };
std::vector<Accumulator> vec;
std::vector<std::string> lines;
// in phda9
int wfgets(char *str, int count, FILE  *fp);
void wfputs(const char *str,FILE *fp);

void loadFile(const char *fname) {
   
    line_count = 0;
    int  state = expect_page;
    Accumulator acc;
    FILE* file = fopen(fname, "rb");
    while (wfgets(s, 8192*8, file) )  {
         #ifdef DUMPARTICLE
        char *pt = strstr(s, "<title>");
        if (pt) acc.title=s,acc.title.pop_back();
        if (strstr(s, "infobox ") || strstr(s, "infobox_")  || strstr(s, "Infobox_") || strstr(s, "Infobox ") ) acc.infobox=s,acc.infobox.pop_back();
        if (strstr(s, "#REDIRECT") || strstr(s, "#redirect") || strstr(s, "softredirect")|| strstr(s, "#Redirect")|| strstr(s, "#REdirect")) acc.redirect=s,acc.redirect.pop_back();
        #endif
    char *p = strstr(s, patterns1[state]);
    if (p) {
      if (state==expect_page){
           acc.start = line_count;
      }else if(state==expect_id){
           char *p = strstr(s, patterns1[1]); //id
           if (p){
               p=p+4;
               acc.id = atoi(p);
           }
      }else if(state==expect_pageend){
           acc.end = line_count;
      }
      state = transitions1[state];
      if (state == expect_page){
        vec.push_back(acc);
         #ifdef DUMPARTICLE
        acc.title="",acc.infobox="",acc.redirect="";
        #endif
       }
    } 
    line_count++;
    std::string so=std::string(s);
    lines.push_back(so);
  }
  fclose(file);
  
}
void reorder() {
    std::vector<int> positions;
    std::vector<int> used(NUM_OF_ARTICLES, 0);
    
    loadFile(".main");

    // Article numbers need to be remapped (see article_remap.cpp).
    // Here we read enwik9 in order to generate the article number mapping.
    std::vector<int> remap(NUM_OF_ARTICLES + 4, 0);
    FILE* infile = fopen(".main", "rb");
    int count1 = -1, count2 = -1;
    bool redirect = false;
    static const char* prefix[5] = {
      "      <text xml:space=\"preserve\">#REDIRECT",
      "      <text xml:space=\"preserve\">#redirect",
      "      <text xml:space=\"preserve\">#Redirect",
      "      <text xml:space=\"preserve\">#REdirect",
      "      <text xml:space=\"preserve\">{{softredirect",
    };
    static const size_t plen[5] = {42, 42, 42, 42, 46};
    while (infile && wfgets(s, 8192*8, infile)) {
      size_t slen = strlen(s);
      while (slen > 0 && (s[slen - 1] == '\n' || s[slen - 1] == '\r')) s[--slen] = '\0';
      for (int p = 0; p < 5; ++p) {
        if (slen >= plen[p] && strncmp(s, prefix[p], plen[p]) == 0) {
          redirect = true;
          break;
        }
      }
      if (slen == 8 && strcmp(s, "  <page>") == 0) {
        if (count2 >= 0 && count2 < (int)remap.size()) remap[count2] = count1;
        if (!redirect) {
          ++count2;
        }
        ++count1;
        redirect = false;
      }
    }
    if (infile) fclose(infile);

    FILE* infile2 = fopen(".new_article_order", "rb");
    while (infile2 && wfgets(s, 8192*8, infile2)) {
      size_t slen = strlen(s);
      while (slen > 0 && (s[slen - 1] == '\n' || s[slen - 1] == '\r')) s[--slen] = '\0';
      if (slen == 0) continue;
      int res = remap[atoi(s)];  // Article numbers get remapped.
      positions.push_back(res);
      used[res] = 1;
    }
    if (infile2) fclose(infile2);
  
    if (positions.size() < NUM_OF_ARTICLES) {
        for (int i = 0; i < NUM_OF_ARTICLES; i++) {
            if (used[i] == 0) {
                positions.push_back(i);
            }
       }
    }
			  
  FILE* out = fopen(".main_reordered", "wb");
  std::string so;
  for(int i = 0; i < positions.size(); i++) {
    int pos = positions[i];
     #ifdef DUMPARTICLE
     printf("%d\t%d\t%d\t%d\t%s\t%s\t%s\n",pos,vec[pos].id,vec[pos].start,vec[pos].end,vec[pos].title.c_str(),vec[pos].infobox.c_str(),vec[pos].redirect.c_str());
     #else
    for(int j = vec[pos].start; j <= vec[pos].end; j++) {
      so=lines[j];
      wfputs(so.c_str(),out);
    }
    #endif
  } 
  #ifdef DUMPARTICLE
  exit(0);
  #endif
  fclose(out);
  vec.clear();
  std::vector<Accumulator>(vec).swap(vec);  // Why C++? why
  lines.clear();
  std::vector<std::string>(lines).swap(lines);
}

void sort() {
  loadFile(".main_decomp_restored");
 
  std::sort(vec.begin(), vec.end(),
      [](const Accumulator& a, const Accumulator& b) { return a.id < b.id; });
	  
  FILE* out = fopen(".main_decomp_restored_sorted", "wb");
  std::string so;
  for(int i =0; i < vec.size(); i++) {
    for(int j = vec[i].start; j <= vec[i].end; j++) {
      so=lines[j];
      wfputs(so.c_str(),out);
    }
  }
  
  fclose(out);
  vec.clear();
  std::vector<Accumulator>(vec).swap(vec);
  lines.clear(); 
  std::vector<std::string>(lines).swap(lines); 
}
#endif // ARTICLE_REORDER_H 
