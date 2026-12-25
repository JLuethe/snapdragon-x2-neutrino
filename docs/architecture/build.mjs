import {readFileSync,writeFileSync} from 'node:fs'
const nu=readFileSync('Nu.png').toString('base64')
const c='#58e6ff',v='#bc97ff',g='#5ff4c2',w='#f2f7ff',d='#a4b8d1',b='#2b425e',p='#f1a0f7'
let svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="3840" height="2160" viewBox="0 0 1920 1080"><title>Neutrino-2-X2 • Ghostdrake on Snapdragon X2</title><desc>Inkling-2-Mini reuses twelve middle layers three times. This diagram explains routing, weight compression, cached attention, speculative decoding and the Oryon CPU and Hexagon NPU ports.</desc>'
const put=x=>svg+=x+'\n'
const text=(x,y,s,size=18,color=w,weight=400,anchor='start',tracking=0,mono=false)=>put('<text x="'+x+'" y="'+y+'" font-family="'+(mono?'JetBrainsMono Nerd Font, Liberation Mono, monospace':'Liberation Sans, Arial, sans-serif')+'" font-weight="'+weight+'" font-size="'+size+'" text-anchor="'+anchor+'" letter-spacing="'+tracking+'" fill="'+color+'">'+s+'</text>')
const tag=(x,y,s,color=c,size=14,anchor='start')=>text(x,y,s,size,color,600,anchor,1.5,true)
const rect=(x,y,W,H,fill,stroke='none',r=0,opacity=1)=>put('<rect x="'+x+'" y="'+y+'" width="'+W+'" height="'+H+'" rx="'+r+'" fill="'+fill+'" stroke="'+stroke+'" opacity="'+opacity+'"/>')
const path=(a,col=b,sw=1,fill='none',extra='')=>put('<path d="'+a+'" stroke="'+col+'" stroke-width="'+sw+'" fill="'+fill+'" '+extra+'/>')
const dot=(x,y,r,col)=>put('<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+col+'"/>')
const rule=(x,y,X,Y,col=b,sw=1)=>path('M'+x+' '+y+' L'+X+' '+Y,col,sw)
const arrow=(x,y,X,col=c)=>{rule(x,y,X,y,col,1.6);path('M'+(X-6)+' '+(y-5)+'l6 5-6 5',col,1.7)}
const start=(name)=>put('<g id="'+name+'">'),end=()=>put('</g>')
put('<defs><pattern id="grid" width="32" height="32" patternUnits="userSpaceOnUse"><path d="M32 0H0V32" fill="none" stroke="#30566f" opacity=".20"/></pattern><radialGradient id="bg"><stop stop-color="#182453"/><stop offset="1" stop-color="#070f20"/></radialGradient><radialGradient id="light"><stop stop-color="#7747ff" stop-opacity=".43"/><stop offset="1" stop-color="#3931c0" stop-opacity="0"/></radialGradient><linearGradient id="chip" x2="1" y2="1"><stop stop-color="#17534e"/><stop offset="1" stop-color="#081b2e"/></linearGradient><linearGradient id="band"><stop stop-color="#0d1a30"/><stop offset="1" stop-color="#09252e"/></linearGradient>')
for(let [name,a,z] of [['ice','#157eac','#102556'],['loop','#9a70ef','#312270'],['out','#158ca5','#0b4057']])put('<linearGradient id="'+name+'" x2="1" y2=".4"><stop stop-color="'+a+'"/><stop offset="1" stop-color="'+z+'"/></linearGradient>')
put('</defs>')
start('background');rect(0,0,1920,1080,'#070f20')
rect(425,100,980,770,'url(#bg)');rect(0,0,1920,1080,'url(#grid)')
rect(505,160,835,620,'url(#light)')
for(let x of [48,488,1339,1872])for(let y of [151,787,1020]){rule(x-5,y,x+5,y,d);rule(x,y-5,x,y+5,d)}
for(let x of [488,1339])rule(x,172,x,764)
rule(48,151,1872,151);rule(48,787,1872,787);rule(48,1020,1872,1020);end()
start('identity')
tag(50,40,'GHOSTDRAKE    /    SNAPDRAGON X2',c,15)
text(46,116,'NEUTRINO-2',74,w,700,'start',-3)
text(472,116,'-X2',74,c,700,'start',-3)
text(616,84,'Tiny particle. Massive intelligence.',27,w,700)
text(617,115,'How a looped language model runs on a laptop NPU',19,d)
for(let [x,n,label,col] of [[1228,'26.4B','PARAMETERS',w],[1446,'24 → 48','LAYERS → VISITS',v],[1682,'8 / 128','EXPERTS USED',c]]){
rule(x-27,53,x-27,119,b);text(x,88,n,39,col,700);tag(x,116,label,d,13)}
end()
start('compare')
tag(50,192,'01   /   MODEL FAMILIES')
text(49,230,'Four ways to process text',29,w,700)
let families=[['Dense transformer','Each token uses the same MLP.'],['Sparse mixture of experts','A router picks a few experts.'],['Diffusion  /  LLaDA','Refine masked tokens in parallel.'],['Looped MoE  /  Neutrino-2','Route, revisit layers, predict next.']]
for(let i=0;i<4;i++){
 let y=278+i*75,k=[d,c,p,v][i]
 if(i===3)rect(44,y-34,423,68,'#1c1a3d','#51458a',8)
 text(176,y-3,families[i][0],20,i===3?v:w,700);text(176,y+20,families[i][1],17,d)
 if(i===0){rule(58,y,148,y,k,2);for(let j=0;j<5;j++)rect(58+j*20,y-15,11,30,'#273e5d',k,2)}
 if(i===1||i===3){
 for(let j=0;j<5;j++){let col=[1,3].includes(j)?k:b;path('M62 '+y+' L100 '+(y-21+j*10.5)+' L142 '+y,col,1.4);rect(95,y-25+j*10.5,13,8,col,'none',2)}
 dot(62,y,5,k);dot(142,y,5,k)
 if(i===3)path('M143 503 C158 540 53 539 62 514 l-6 5 m6-5 4 8',v,1.5)}
 if(i===2)for(let j=0;j<3;j++)for(let h=0;h<6;h++)rect(57+h*16,y-20+15*j,12,10,[0,2,4,1,0,3][h]<=j*2?k:'#241b38',p,1)
}
rule(50,555,457,555)
end()
start('router')
tag(50,590,'02   /   EXPERT ROUTING')
text(49,626,'Eight experts per visit',28,w,700)
const selected=[1,14,20,41,51,76,97,119]
for(let i=0;i<128;i++)rect(51+i%16*15,647+Math.floor(i/16)*15,11,11,selected.includes(i)?c:'#203555',selected.includes(i)?'#bcfcff':'#385175',2)
text(315,673,'128 choices',20,w,700)
text(315,701,'The router selects',16,d)
text(315,722,'a fresh set for',16,d)
text(315,743,'each token.',16,d)
end()
start('engine')
tag(523,192,'03   /   INKLING-2-MINI',v)
text(522,234,'The looped decoder',38,w,700)
text(1303,193,'6 + (12 × 3) + 6 = 48',23,v,700,'end')
text(1303,222,'visits per token',17,d,400,'end')
for(let i=0;i<100;i++){let x=542+(i*317%748),y=258+(i*151%451);dot(x,y,i%9===0?1.5:.7,['#4c689a','#5477bf','#7f76e2'][i%3])}
put('<ellipse cx="870" cy="488" rx="205" ry="120" fill="none" stroke="#8862fa" stroke-dasharray="4 8" opacity=".55" transform="rotate(-13 870 488)"/>')
for(let i=0;i<3;i++)path('M680 '+(507+i*17)+' C654 388 1182 272 1149 '+(459+i*10),'#8967ed',1.4,'none','opacity=".65"')
const plate=(x,y,col,grad,top)=>{
 put('<g transform="translate('+x+' '+y+')">')
 path('M-155 0L0 42 155 0V6L0 48-155 6Z',col,1,'#101938')
 path('M-155 0L0-42 155 0 0 42Z',col,1.4,'url(#'+grad+')')
 if(top){
 for(let i=1;i<8;i++){
 let a=i/8
 for(let s of [-1,1])rule(-155*s*a,-42+42*a,155*s*(1-a),42*a,col,.55)}
 path('M-52 0L0-14 52 0 0 14Z',col,1.7,'#202750')
 dot(0,0,5,col)}
 for(let j=0;j<4;j++)dot(93+10*j,20-j*2.7,1.4,col)
 end()}
for(let i=5;i>=0;i--)plate(854,603+i*9,c,'out',!i)
for(let i=11;i>=0;i--)plate(854,420+i*10,v,'loop',!i)
for(let i=5;i>=0;i--)plate(854,306+i*9,c,'ice',!i)
for(let [y,main,sub,col] of [[329,'6 entry layers','Read token context',c],[472,'12 layers × 3','Shared weights',v],[631,'6 exit layers','Refine the result',c]]){
text(524,y-6,main,21,col,700);text(524,y+18,sub,17,d);rule(682,y,704,y,col);dot(704,y,3,col)}
for(let i=0;i<3;i++)path('M1149 '+(459+i*10)+' C1102 '+(570+i*15)+' 706 '+(610+i*15)+' 680 '+(507+i*17),['#936afe','#c599ff','#9579ff'][i],2.3)
path('M714 553l-20-8 9 18Z',v,1,v)
put('<image id="Nu" x="967" y="231" width="338" height="338" xlink:href="data:image/png;base64,'+nu+'"/>')
text(1047,575,'What changes each pass?',20,w,700)
text(1047,605,'The weights stay fixed.',18,d)
text(1047,630,'Learned gates mix in signals',18,d)
text(1047,655,'from the previous pass.',18,d)
for(let [x,s,col] of [[525,'Input tokens',c],[732,'48 visits',v],[905,'Output scores',c],[1140,'Next token',w]])text(x,749,s,21,col,700)
arrow(665,742,709);arrow(829,742,882,v);arrow(1065,742,1116)
end()
start('compression')
tag(1371,192,'04   /   FERMION RESEARCH',p)
text(1370,231,'Compressing the weights',30,w,700)
text(1371,286,'52.8 GB',39,d,700);arrow(1535,273,1594,p);text(1620,286,'4.8 GB',39,p,700)
tag(1372,313,'FP16 ESTIMATE',d,13);tag(1621,313,'RELEASE SIZE',p,13)
for(let j=0;j<11;j++)rect(1372+j*19,329,15,12,'#a69cd1','none',2)
rect(1621,329,15,12,p,'none',2)
text(1660,340,'11× smaller',17,p,700)
text(1371,376,'Packed expert weights use variable bit rates.',19,w)
text(1371,403,'A codebook maps compact indices to values.',19,d)
text(1371,436,'98.8% of original accuracy across nine benchmarks',17,p,700)
text(1371,460,'Reported by Fermion for Neutrino-2.',16,d)
rule(1370,483,1871,483)
end()
start('cache')
tag(1371,514,'05   /   GHOSTDRAKE-KV',c)
text(1370,550,'Attention memory at 8K',29,w,700)
text(1371,579,'40 local windows of 1,024 tokens. Eight global visits.',17,d)
tag(1372,611,'FORMAT',d,12);tag(1748,611,'KV MiB',d,12,'end');tag(1868,611,'L2 ERROR',d,12,'end')
for(let [i,[s,num,e,col]] of [['FP16','418.50','0.028%',d],['INT8','215.79','0.80%',g],['K8 / V4','163.48','10.48%',c],['INT4','111.16','18.74%',v]].entries()){
 let y=638+27*i;text(1371,y,s,17,col,700);rect(1460,y-12,190,10,'#1a2d47','none',2);rect(1460,y-12,190*Number(num)/418.5,10,col,'none',2)
 text(1748,y,num,18,w,600,'end');text(1868,y,e,18,col,600,'end')}
text(1371,751,'Error measures one synthetic attention head against FP32.',16,d)
text(1371,772,'Full-length language quality still needs testing.',16,d)
end()
start('draft')
tag(50,824,'06   /   EAGLE-3',v)
text(49,862,'Draft several tokens. Verify together.',29,w,700)
text(50,895,'A three-layer draft proposes a continuation. The target checks it in one batch.',18,d)
let x=51
for(let [i,s] of ['The','capital','of','France','is','Lyon'].entries()){
 let W=[76,109,58,113,55,88][i],err=i===5
 rect(x,920,W,40,err?'#3a1b32':'#102d38',err?'#eb879e':'#2b837f',6)
 text(x+W/2,947,s,21,err?'#ff9fb0':g,600,'middle')
 if(err)rule(x+15,941,x+W-15,941,'#ff9fb0',2)
 x+=W+9}
arrow(x+5,941,x+47,v)
rect(x+60,920,104,40,'#28214c',v,6);text(x+112,947,'Paris',21,v,700,'middle')
tag(51,989,'ACCEPT THE MATCHING PREFIX',g,13);tag(428,989,'ROLL BACK AND REPLACE',v,13)
end()
start('snapdragon')
rect(825,798,1047,212,'url(#band)','#205056',13)
tag(851,825,'07   /   GHOSTDRAKE ON THE ASUS ZENBOOK A16',v)
text(850,859,'Neutrino-2 on Snapdragon',30,w,700)
text(851,888,'We decoded Fermion’s packed weights and reorganized them for each processor.',18,w)
for(let [i,label,details,col] of [
 [0,'Oryon CPU','We wrote a C++ engine that runs experts with Arm Neon.',c],
 [1,'Hexagon v81 NPU','We tiled weights for HMX and ran kernels via FastRPC.',g]]){
 const y=923+i*33
 text(851,y,label,19,col,700)
 text(1031,y,details,18,d)
 path('M1550 '+(y-6)+'h30l20 '+(i?-2:-18)+'h20',col,1.8)
 dot(1550,y-6,3,col)}
text(851,989,'Given “The capital of France is”, both paths matched all seven reference tokens.',17,g,600)
put('<g transform="translate(1724 910)">')
for(let i=-6;i<=6;i++){
 for(let side of [-1,1]){
  rule(i*13,side*70,i*13,side*79,'#45948f',4)
  rule(side*93,i*10,side*103,i*10,i<0?c:g,3)}}
rect(-94,-71,188,142,'#102c34','#509da4',7)
tag(0,-45,'SNAPDRAGON X2',w,14,'middle')
for(let [y,label,unit,col] of [[ -32,'CPU','NEON',c],[17,'NPU','HVX + HMX',g]]){
 rect(-83,y,166,42,'#0a2030',col,5)
 text(-72,y+27,label,17,col,700)
 text(73,y+27,unit,16,w,600,'end')}
end()
end()
start('credits')
tag(50,1057,'NEUTRINO-2-X2',w,14)
text(274,1057,'Thinking Machines Lab   /   Inkling-2-Mini',16,d)
text(740,1057,'Fermion Research   /   Neutrino-2',16,d)
text(1170,1057,'JLuethe   /   Ghostdrake',16,d)
tag(1870,1057,'ARCHITECTURE     01 / 01',c,13,'end')
end()
put('</svg>')
writeFileSync('Neutrino-2-X2.svg',svg)
const html=readFileSync('viewer.html','utf8').replace('<!--ART-->',svg)
writeFileSync('index.html',html)
