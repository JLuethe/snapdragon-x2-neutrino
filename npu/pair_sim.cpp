#include <stdio.h>
#include <stdint.h>
#include <hexagon_standalone.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include "dot_pair.hpp"
alignas(128) static int8_t w[2*2304],x[2304];
int main() {
  SIM_ACQUIRE_HVX;
  SIM_SET_HVX_DOUBLE_MODE;
  unsigned state=42;
  auto next=[&](){state=state*1664525u+1013904223u;return int8_t(state>>24);};
  for(int n=1152;n<=2304;n*=2){
    for(int trial=0;trial<32;trial++){
      int ref[2]={}, out[2];
      for(int i=0;i<n;i++){
        x[i]=next();
        for(int j=0;j<2;j++){
          w[n*j+i]=next();
          ref[j]+=int(w[n*j+i])*int(x[i]);
        }
      }
      dot_pair(w,x,n,out);
      if(out[0]!=ref[0]||out[1]!=ref[1])return 1;
    }
    printf("{\"columns\":%d,\"exact_products\":64}\n",n);
  }
  SIM_RELEASE_HVX;
}
